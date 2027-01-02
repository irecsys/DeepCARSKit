# @Time   : 2026/02
# @Author : Yong Zheng
# @Notes  : Inherit from recbole.trainer.Trainer

"""Train one fold, select on VALID and evaluate the selected state."""


import copy
import csv
from time import perf_counter
import math
import logging
from pathlib import Path

import torch
from deepcarskit.utils.checkpoint import load_checkpoint, save_checkpoint
import os
from torch.utils.tensorboard import SummaryWriter

from tqdm import tqdm

from deepcarskit.data import LabledDataSortEvalDataLoader
from deepcarskit.evaluator import CARSCollector
from .diagnostics import NonFiniteLoss, ValidationStats, diagnose
from deepcarskit._vendor.recbole.trainer import Trainer
from deepcarskit._vendor.recbole.data import FullSortEvalDataLoader
from deepcarskit._vendor.recbole.utils import EvaluatorType, set_color, get_gpu_usage
from deepcarskit.evaluator import Evaluator

class TrainerWithBestEpoch:
    """Recover the first epoch matching the selected RecBole validation score."""

    def __init__(self, trainer):
        """Store the wrapped trainer for tracking the selected epoch.

        Args:
            trainer (Trainer): Wrapped trainer returning validation score, metrics and
                epoch.
        """
        self.trainer = trainer
        self.best_epoch = None
        self.best_valid_score = None

    def fit(self, train_data, valid_data=None, **kwargs):
        # fit from parent class
        """Delegate training and identify the earliest matching validation score.

        Args:
            train_data (DataLoader): Batches of FIT interactions.
            valid_data (DataLoader or None): Selection batches, or None to train without
                validation. Defaults to ``None``.
            **kwargs (object): Additional training options passed to the wrapped trainer.

        Returns:
            tuple: Best score, validation metrics and selected epoch if found.
        """
        best_score, best_result, _ = self.trainer.fit(train_data, valid_data, **kwargs)

        # iterations to find the best epoch
        best_epoch = None
        for epoch, struct in getattr(self.trainer, "_epoch_structs", {}).items():
            result = self.trainer.evaluator.evaluate(struct)
            score = result.get("valid_score", None)
            if score == self.trainer.best_valid_score:
                best_epoch = epoch
                break

        self.best_epoch = best_epoch
        self.best_valid_score = self.trainer.best_valid_score
        return best_score, best_result, self.best_epoch



class CARSTrainer(Trainer):
    """Extend RecBole with per-fold selection, same-context masks and diagnostic reports."""
    def __init__(self, config, model):
        # RecBole 1.0.1's Trainer hardcodes ./log_tensorboard in its initializer.
        # Initialize the fields used by its optimizer, batch loop and evaluator here.
        """Initialize the fold optimizer, CARS collector and unrounded selection metric.

        Args:
            config (CARSConfig): Resolved settings for the current dataset, model and
                task.
            model (torch.nn.Module): Initialized recommender for this fold.
        """
        self.config, self.model = config, model
        self.logger = logging.getLogger()
        self.checkpoint_dir = config["checkpoint_dir"]
        Path(self.checkpoint_dir).mkdir(parents=True, exist_ok=True)
        self.saved_model_file = str(Path(self.checkpoint_dir) / "checkpoint.pth")
        self.clip_grad_norm = config["clip_grad_norm"]
        self.learner = config["learner"]
        self.learning_rate = config["learning_rate"]
        self.weight_decay = config["weight_decay"]
        self.epochs = config["epochs"]
        self.eval_step = min(config["eval_step"], self.epochs)
        self.stopping_step = config["stopping_step"]
        self.valid_metric = config["valid_metric"].lower()
        self.valid_metric_bigger = config["valid_metric_bigger"]
        self.test_batch_size = config["eval_batch_size"]
        self.device = config["device"]
        self.gpu_available = self.device.type == "cuda"
        self.eval_type = config["eval_type"]
        self.start_epoch = self.cur_step = 0
        self.best_valid_score = float("-inf" if self.valid_metric_bigger else "inf")
        self.best_valid_result = None
        self.train_loss_dict = {}
        self.tot_item_num = None
        self.optimizer = self._build_optimizer()
        self.tensorboard = SummaryWriter(config["tensorboard_dir"])
        self.eval_collector = CARSCollector(config)
        self.evaluator = Evaluator(config)
        self.config = config
        self._epoch_structs = {}  # save struct for each epoch
        self._warned_empty_eval = False

        self.item_tensor = None
        self.validation_stats = None
        self.diagnostics = None

    def _check_nan(self, loss):
        # RecBole calls this after calculate_loss, before backward and step.
        """Reject both infinite and NaN losses before updating parameters."""
        value = loss.item()
        if not math.isfinite(value):
            raise NonFiniteLoss(value)

    def _curve(self, epoch, start, loss, score=None, is_best=False):
        """Append one-based epoch and raw selection data to the learning curve."""
        row = dict(epoch=epoch + 1, train_loss=loss, valid_score=score, is_best=int(is_best),
                   wall_seconds=perf_counter() - start)
        if not self.config["ranking"]:
            row["clipped_valid_score"] = (self.evaluator.clipped_valid.get(self.valid_metric)
                                          if score is not None else None)
        if self.config["negative_sampling"]["enabled"]:
            row.update(self.sampling_counts)
        path = Path(self.checkpoint_dir) / "curve.csv"
        with path.open("w" if epoch == 0 else "a", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            if not stream.tell():
                writer.writeheader()
            writer.writerow(row)

    def _save_checkpoint(self, epoch, verbose=True):
        """Write a portable fold checkpoint with plain configuration values."""
        save_checkpoint(self.saved_model_file, self, epoch)

    def resume_checkpoint(self, resume_file):
        """Restore a DeepCARSKit checkpoint on the trainer device.

        Args:
            resume_file (str or Path): Compatible fold checkpoint containing optimizer
                state.

        Returns:
            None: Restores weights, optimizer, next epoch and validation results.
        """
        obj = load_checkpoint(resume_file, map_location=self.device)
        self.model.load_state_dict(obj["state_dict"])
        self.optimizer.load_state_dict(obj["optimizer"])
        self.start_epoch = obj["epoch"] + 1
        self.best_valid_score = obj["best_valid_score"]
        self.best_valid_result = obj["best_valid_result"]

        if "sampling_resume" in obj:
            self._resume = obj["sampling_resume"]
            torch.set_rng_state(self._resume["torch_rng"].cpu())
            if self.gpu_available and "cuda_rng" in self._resume:
                torch.cuda.set_rng_state(self._resume["cuda_rng"].cpu(), self.device)

    def _sampling_state(self, first, evaluations, selected, best_state):
        """Keep selection and shuffle/dropout state, never sampled training rows."""
        state = dict(first=first, evaluations=evaluations, selected=selected,
                     best_epoch=self.best_epoch, best_state=best_state, cur_step=self.cur_step,
                     counts=self.epoch_zero_counts, losses=dict(self.train_loss_dict),
                     torch_rng=torch.get_rng_state())
        if self.gpu_available:
            state["cuda_rng"] = torch.cuda.get_rng_state(self.device)
        struct = self._epoch_structs.get(self.best_epoch)
        if self.config["report_uc_split"] and struct is not None:
            state["valid_topk"] = struct.get("rec.topk")
        return state

    def _build_empty_eval_result(self):
        """Construct a metric mapping for a loader with no eligible queries."""
        result = {}
        metric_names = [metric.lower() for metric in self.config['metrics']]

        for metric in metric_names:
            metric_obj = self.evaluator.metric_class.get(metric)
            if self.config['eval_type'] == EvaluatorType.RANKING and getattr(metric_obj, 'metric_type', None) == EvaluatorType.RANKING:
                for k in self.config['topk']:
                    result[f'{metric}@{k}'] = 0.0
            else:
                result[metric] = 0.0

        if self.config['eval_type'] == EvaluatorType.RANKING and 'precision' in metric_names and 'recall' in metric_names:
            for k in self.config['topk']:
                result[f'f1@{k}'] = 0.0

        return result

    def _full_sort_batch_eval(self, batched_data):
        """Score the same item grid as RecBole, keeping masks on the scoring device."""
        interaction, history, users, items = batched_data
        queries = interaction.to(self.device)
        try:
            scores = self.model.full_sort_predict(queries)
        except NotImplementedError:
            pairs = queries.repeat_interleave(self.tot_item_num)
            pairs.update(self.item_tensor.repeat(len(queries)))
            if len(pairs) <= self.test_batch_size:
                scores = self.model.predict(pairs)
            else:
                scores = self._spilt_predict(pairs, len(pairs))
        scores = scores.view(-1, self.tot_item_num)
        scores[:, :2].fill_(-torch.inf)
        if history is not None:
            indices = tuple(t.to(scores.device) for t in history)
            scores.index_put_(indices, scores.new_full((), -torch.inf))
        return queries, scores, users.to(scores.device), items.to(scores.device)

    @torch.no_grad()
    def evaluate(self, eval_data, load_best_model=False, model_file=None, show_progress=False, epoch=None):
        """Score a fold without gradients and restore the caller's training mode.

        Unlike RecBole's default, this uses the current weights unless reloading
        is explicitly requested. The CARS evaluator retains raw VALID errors.

        Args:
            eval_data (DataLoader or None): Validation or test batches, or None to skip
                evaluation.
            load_best_model (bool): Reload the selected checkpoint before scoring if
                True. Defaults to ``False``.
            model_file (str or Path or None): Explicit checkpoint or None for the trainer
                path. Defaults to ``None``.
            show_progress (bool): Display per-batch progress when True. Defaults to
                ``False``.
            epoch (int or None): Zero-based epoch for retained results, or None for the
                current epoch. Defaults to ``None``.

        Returns:
            dict or None: Stage metrics, or None if no loader was supplied.
        """
        was_training = self.model.training
        try:
            return self._evaluate(eval_data, load_best_model, model_file, show_progress, epoch)
        finally:
            self.model.train(was_training)

    def _evaluate(self, eval_data, load_best_model, model_file, show_progress, epoch):
        """Collect scores for this stage and export requested TEST observations."""
        if eval_data is None:
            return

        if epoch is None:
            epoch = getattr(self, 'current_epoch', None)

        if load_best_model:
            checkpoint_file = model_file if model_file else self.saved_model_file
            checkpoint = load_checkpoint(checkpoint_file, map_location=self.device)
            self.model.load_state_dict(checkpoint['state_dict'])
            self.model.load_other_parameter(checkpoint.get('other_parameter'))
            self.logger.info(f'Loading model structure and parameters from {checkpoint_file}')

        eval_data_len = len(eval_data) if hasattr(eval_data, '__len__') else None
        if eval_data_len == 0:
            if hasattr(self.eval_collector, 'clear'):
                self.eval_collector.clear()
            if not self._warned_empty_eval:
                self.logger.warning(
                    'Validation/evaluation split contains no positive samples after threshold filtering; '
                    'returning zero metrics for this evaluation pass.'
                )
                self._warned_empty_eval = True
            return self._build_empty_eval_result()

        self.model.eval()

        if isinstance(eval_data, LabledDataSortEvalDataLoader):
            # LabledDataSortEvalDataLoader follows the same batch contract as full-sort evaluation.
            eval_func = self._full_sort_batch_eval
            if self.item_tensor is None:
                self.item_tensor = eval_data.dataset.get_item_feature().to(self.device)
        elif isinstance(eval_data, FullSortEvalDataLoader):
            eval_func = self._full_sort_batch_eval
            if self.item_tensor is None:
                self.item_tensor = eval_data.dataset.get_item_feature().to(self.device)
        else:
            eval_func = self._neg_sample_batch_eval

        if self.config['eval_type'] == EvaluatorType.RANKING:
            self.tot_item_num = eval_data.dataset.item_num

        if hasattr(self.eval_collector, 'clear'):
            self.eval_collector.clear()

        iter_data = tqdm(eval_data, total=len(eval_data), ncols=100,
                         desc=set_color("Evaluate", 'pink')) if show_progress else eval_data

        for batch_idx, batched_data in enumerate(iter_data):
            interaction, scores, positive_u, positive_i = eval_func(batched_data)
            if self.gpu_available and show_progress:
                iter_data.set_postfix_str(set_color('GPU RAM: ' + get_gpu_usage(self.device), 'yellow'))
            self.eval_collector.eval_batch_collect(scores, interaction, positive_u, positive_i)
            if self.validation_stats is not None:
                self.validation_stats.observe(scores, positive_u, positive_i)

        # collect model info
        self.eval_collector.model_collect(self.model)

        # make sure struct has necessary keys
        struct = self.eval_collector.get_data_struct()

        stage = getattr(eval_data.dataset, "stage", None)
        split = self.config["ranking"] and self.config["report_uc_split"]
        if self.config["save_per_uc_metrics"] or (split and stage == "VALID"):
            if epoch is not None:
                self._epoch_structs[epoch] = struct
            else:
                self._epoch_structs[-1] = struct
                self.logger.warning("evaluate called without epoch, saving struct to -1 key")

        collect = (self.config["save_per_query_metrics"] or self.config["protocol_b"] or split
                   if self.config["ranking"] else self.config["save_rating_predictions"])
        if stage == "TEST" and collect:
            self.test_struct = struct
        result = self.evaluator.evaluate(struct, dataset=eval_data.dataset)
        result = {k.lower(): v for k, v in result.items()}
        return result

    def save_best_per_uc(self, best_epoch):
        """Export retained user-context metrics for the selected epoch.

        Args:
            best_epoch (int): Zero-based index of a retained evaluation.

        Returns:
            None: Writes the table or logs a warning if no structure was retained.
        """
        if best_epoch not in self._epoch_structs:
            self.logger.warning(f"No struct recorded for epoch {best_epoch}")
            return

        struct = self._epoch_structs[best_epoch]
        save_folder = self.config.save_per_uc_folder
        dataset_name = self.config.dataset
        model_name = self.config.model
        fold_num = self.config["current_fold"]

        os.makedirs(save_folder, exist_ok=True)
        file_name = f"{dataset_name}_{model_name}_fold{fold_num}.csv"
        file_path = os.path.join(save_folder, file_name)

        self.evaluator.evaluate_per_uc(struct, save_path=file_path)
        self.logger.info(f"Best epoch per-UC metrics saved to {file_path}")

    def fit(self, train_data, valid_data=None, saved=True, show_progress=False, **kwargs):
        """Select strictly better VALID scores and restore the best in-memory state.

        Patience counts evaluations. Ties preserve the earlier epoch, and the
        returned triple adds a zero-based epoch to the RecBole score and metrics.

        Args:
            train_data (DataLoader): Batches of FIT interactions.
            valid_data (DataLoader or None): Selection batches, or None to train without
                validation. Defaults to ``None``.
            saved (bool): Write checkpoints when True. Selection in memory is independent
                of this flag. Defaults to ``True``.
            show_progress (bool): Display per-batch progress when True. Defaults to
                ``False``.
            **kwargs (object): Additional training options passed to the wrapped trainer.

        Returns:
            tuple: Best score, metric mapping and selected epoch, which is None without
                selection.

        Raises:
            NonFiniteLoss: A training loss is NaN or infinite.
        """
        self.best_epoch = best_epoch = best_state = None
        self.early_stopped = self.hit_epoch_limit = False
        sampled = self.config["negative_sampling"]["enabled"]
        self.updates_per_epoch = 0 if sampled else len(train_data)
        options = self.config["diagnostics"]
        first, evaluations, stopped, selected = None, 0, False, {}
        self.train_loss_dict.clear()
        if sampled and hasattr(self, "_resume"):
            state = self._resume
            self.epoch_zero_counts = state["counts"]
            first, evaluations, selected = state["first"], state["evaluations"], state["selected"]
            self.best_epoch = best_epoch = state["best_epoch"]
            self.cur_step = state["cur_step"]
            best_state = state["best_state"]
            self.train_loss_dict.update(state["losses"])
            if "valid_topk" in state:
                self._epoch_structs[best_epoch] = {"rec.topk": state["valid_topk"]}
            del self._resume
        # FIT's interaction tensor is shuffled in place by the training loader.
        # Its raw frame has a fixed order, so count positives before iteration.
        stats = (ValidationStats(train_data.dataset) if valid_data is not None and options["enabled"]
                 and hasattr(train_data, "dataset") else None)
        interval = self.eval_step if self.eval_step > 0 else self.epochs
        for epoch in range(self.start_epoch, self.epochs):
            self.current_epoch = epoch
            start = perf_counter()
            try:
                if sampled:
                    train_data.set_epoch(epoch)
                    self.updates_per_epoch = len(train_data)
                    self.sampling_counts = train_data.counts
                    if epoch == 0:
                        self.epoch_zero_counts = self.sampling_counts.copy()
                loss = self._train_epoch(train_data, epoch, show_progress=show_progress)
                loss = sum(loss) if isinstance(loss, tuple) else loss
                if loss is not None and not math.isfinite(loss):
                    raise NonFiniteLoss(loss)
            except NonFiniteLoss as exc:
                self._curve(epoch, start, exc.loss)
                raise
            if options["enabled"] and loss is not None:
                self.train_loss_dict[epoch] = loss
            if valid_data is None:
                if saved and epoch + 1 == self.epochs:
                    self._save_checkpoint(epoch)
                self._curve(epoch, start, loss)
                continue
            if (epoch + 1) % interval:
                self._curve(epoch, start, loss)
                continue
            if stats is not None:
                stats.batches.clear()
                self.validation_stats = stats
            try:
                result = self.evaluate(valid_data, epoch=epoch, show_progress=show_progress)
            finally:
                self.validation_stats = None
            score = result[self.valid_metric]
            if self.valid_metric in self.evaluator.clipped_valid:
                self.logger.info("Fold %s epoch=%s VALID %s raw=%s clipped=%s (information only)",
                                 self.config["current_fold"], epoch, self.valid_metric, score,
                                 self.evaluator.clipped_valid[self.valid_metric])
            if not evaluations:
                first = score
            evaluations += 1
            self.logger.info("Fold %s epoch=%s VALID %s", self.config["current_fold"], epoch, result)
            better = score > self.best_valid_score if self.valid_metric_bigger else score < self.best_valid_score
            if best_epoch is None or better or (
                    not math.isfinite(self.best_valid_score) and math.isfinite(score)):
                selected = stats.export(valid_data.dataset) if stats else {}
                self.best_epoch = best_epoch = epoch
                self.cur_step = 0
                self.best_valid_score, self.best_valid_result = score, result
                best_state = copy.deepcopy(self.model.state_dict())
                if saved:
                    if sampled:
                        self._sampling_resume = self._sampling_state(first, evaluations, selected, best_state)
                    self._save_checkpoint(epoch)
            else:
                self.cur_step += 1
            self._curve(epoch, start, loss, score, epoch == best_epoch)
            self._epoch_structs = {k: v for k, v in self._epoch_structs.items() if k == best_epoch}
            if self.stopping_step > 0 and self.cur_step >= self.stopping_step:
                stopped = True
                self.logger.info(f"Early stop at epoch {epoch}, best epoch {best_epoch}")
                break
        self.early_stopped = stopped
        self.hit_epoch_limit = not stopped and self.current_epoch + 1 == self.epochs
        if sampled and saved and self.start_epoch < self.epochs:
            # Save the live optimizer and weights before restoring the VALID winner.
            self._sampling_resume = self._sampling_state(first, evaluations, selected, best_state)
            save_checkpoint(Path(self.checkpoint_dir) / "last.pth", self, self.current_epoch)
        if best_state is not None:
            self.model.load_state_dict(best_state)
            if options["enabled"]:
                self.diagnostics = diagnose(
                    options, list(self.train_loss_dict.values()), fold=self.config["current_fold"],
                    first=first, best=self.best_valid_score, bigger=self.valid_metric_bigger,
                    selection_metric=self.valid_metric, evaluations=evaluations, best_epoch=best_epoch + 1,
                    last_epoch=self.current_epoch + 1, early_stopped=stopped, **selected)
        return self.best_valid_score, self.best_valid_result, best_epoch
