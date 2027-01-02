# @Time   : 2020/10/6
# @Author : Shanlei Mu
# @Email  : slmu@ruc.edu.cn


# UPDATE:
# @Time   : 2021/12
# @Author : Yong Zheng
# @Notes  : made several changes to adapt it for CARS

"""Coordinate data preparation, fold workers, selection and run reporting."""
import copy
from deepcarskit.trainer.diagnostics import DivergedRun, NonFiniteLoss, report
import math
import multiprocessing
import os
from deepcarskit.utils.cache import load_cache
from pathlib import Path

import torch
from deepcarskit.utils.checkpoint import load_checkpoint

from deepcarskit.config import CARSConfig
from deepcarskit.config.provenance import provenance
from deepcarskit.data import create_dataset, data_preparation, save_split_dataloaders, load_split_dataloaders
from deepcarskit.utils.utils import get_model, get_trainer
from deepcarskit.utils import init_seed
from .outputs import write_trial, write_coverage, atomic_json, create_run, log_to, plain, update_best_log
from .significance import _aggregate_uc_split, _protocol_b, _protocol_b_fold, export_users, export_rows
from .references import FixedPredictor, evaluate_reference
from .utils import _mean, parse_fold_list


THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def _set_threads(threads):
    """Apply the configured CPU thread limit in the current worker."""
    for key in THREAD_ENV:
        os.environ[key] = str(threads)
    torch.set_num_threads(threads)


def _run_fold(args):
    """Evaluate a fold and attach its ID to worker exceptions."""
    try:
        result = eval_folds(args)
        return result, torch.get_num_threads()
    except Exception as exc:
        raise RuntimeError(f"Fold {args[4]} failed: {exc}") from exc


def _map_folds(config, jobs, logger):
    """Execute folds sequentially or in a spawn pool with explicit thread limits."""
    count = config['eval_args']['split']['num_processes']
    if not isinstance(count, int) or count < 1:
        raise ValueError("num_processes must be a positive integer")
    threads = config['threads_per_process']
    if threads is None:
        threads = max(1, (os.cpu_count() or 1) // count)
    if not isinstance(threads, int) or threads < 1:
        raise ValueError("threads_per_process must be a positive integer")
    method = "sequential" if count == 1 else "spawn"
    logger.info(f"CV method={method} processes={count} threads={threads}")
    if count == 1:
        _set_threads(threads)
        results = [_run_fold(job) for job in jobs]
    else:
        # Spawn imports numerical libraries before the pool initializer runs.
        previous = {key: os.environ.get(key) for key in THREAD_ENV}
        try:
            os.environ.update({key: str(threads) for key in THREAD_ENV})
            with multiprocessing.get_context("spawn").Pool(
                    count, initializer=_set_threads, initargs=(threads,)) as pool:
                results = pool.map(_run_fold, jobs)
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
    for fold, (record, effective) in enumerate(results, 1):
        if count > 1:
            # Spawned workers have their own root logger. Relay the completed
            # fold in order, without letting workers race on run.log.
            source = Path(config["run_dir"]) / f"fold_{fold}" / "fold.log"
            logger.info(source.read_text(encoding="utf-8").rstrip())
        logger.info(f"Fold {fold} completed: {record['metrics']} worker threads={effective}")
    return [result for result, _ in results]


def eval_folds(args_tuple):
    """Train or score one fold and optionally evaluate the selected state once.

    Args:
        args_tuple (tuple): FIT and VALID loaders, shared settings, checkpoint flag, fold
            ID and optional TEST loader, in that order.

    Returns:
        dict: Fold metrics and selection details or a divergence record.
    """
    train, valid, shared, saved, fold, test = args_tuple
    config = copy.deepcopy(shared)
    folder = Path(config["run_dir"]) / f"fold_{fold}"
    folder.mkdir()
    config["current_fold"] = fold
    config["checkpoint_dir"] = str(folder)
    config["save_per_uc_folder"] = str(folder)
    config["tensorboard_dir"] = str(folder.parent / "tensorboard" / folder.name)
    with log_to(folder / "fold.log") as logger:
        logger.info(f"Training fold {fold} on {config['device']}")
        if config["save_dataloaders"]:
            save_split_dataloaders(config, (train, valid))
        init_seed(config["seed"], config["reproducibility"])
        model = (FixedPredictor(train.dataset) if config.reference else
                 get_model(config["model"])(config, train.dataset)).to(config["device"])
        trainer = get_trainer(config["MODEL_TYPE"], config["model"])(config, model)
        try:
            if config.reference:
                logger.info("Fixed predictor %s", config.reference)
                score, metrics, epoch = evaluate_reference(trainer, valid)
            else:
                score, metrics, epoch = trainer.fit(
                    train, valid, saved=saved, show_progress=config["show_progress"])
            logger.info(f"Fold {fold} selected epoch={epoch} by VALID {config['valid_metric']}={score}")
            record = {"fold": fold, "score": score, "metrics": metrics, "best_epoch": epoch,
                      "best_valid_score": score, "stop_epoch": trainer.current_epoch,
                      "early_stopped": trainer.early_stopped, "hit_epoch_limit": trainer.hit_epoch_limit,
                      "updates_per_epoch": trainer.updates_per_epoch}
            if config["negative_sampling"]["enabled"] and not config.reference:
                record["epoch_0_counts"] = trainer.epoch_zero_counts
            if config["ranking"] and config["report_uc_split"]:
                selected = trainer._epoch_structs.get(0 if config.reference else epoch)
                record["uc_split"] = {"VALID": trainer.evaluator._uc_split(selected, valid.history)}
            trainer._epoch_structs.clear()
            if test is not None:
                result = trainer.evaluate(test, epoch=epoch, show_progress=config["show_progress"])
                if config["ranking"] and config["save_per_uc_metrics"] and len(test):
                    trainer.save_best_per_uc(epoch)
                if config["save_per_query_metrics" if config["ranking"] else "save_rating_predictions"]:
                    export_rows(config, trainer.evaluator, getattr(trainer, "test_struct", None), test)
                if "uc_split" in record:
                    record["uc_split"]["TEST"] = trainer.evaluator._uc_split(
                        getattr(trainer, "test_struct", None), test.history)
                if config["protocol_b"]:
                    record["_b"] = _protocol_b_fold(trainer.evaluator, getattr(trainer, "test_struct", None))
                coverage = test.dataset.coverage
                if config["ranking"]:
                    for prefix, loader in (("valid_", valid), ("", test)):
                        coverage[prefix + "excluded_positives"] = loader.excluded_positives
                        coverage[prefix + "skipped_queries"] = loader.skipped_queries
                        coverage[prefix + "evaluated_queries"] = loader.pr_end
                else:
                    coverage.update(trainer.evaluator.counts)
                    if "auc" in result:
                        coverage["auc_nan"] = int(math.isnan(result["auc"]))
                        coverage["valid_auc_nan"] = int(math.isnan(metrics["auc"]))
                logger.info(f"Fold {fold} TEST {result}, coverage {coverage}")
                for dim, counts in coverage["test_condition_values"].items():
                    if counts["missing_in_valid"]:
                        logger.warning("Fold %s TEST condition %s absent from VALID: %s",
                                       fold, dim, counts["missing_in_valid"])
                record.update(test_result=result, coverage=coverage)
            elif config.persist_splits:
                record["coverage"] = valid.dataset.split_counts
            for name, file in (("checkpoint", Path(trainer.saved_model_file)),
                               ("csv", folder / f"{config['dataset']}_{config['model']}_fold{fold}.csv")):
                if file.is_file():
                    record[name] = str(file.relative_to(folder.parent))
            record["_diagnostics"] = trainer.diagnostics
            return record
        except NonFiniteLoss as exc:
            logger.error("Fold %s DIVERGED epoch=%s %s", fold, trainer.current_epoch, exc)
            diagnostic = dict(fold=fold, signals=["diverged"], nonfinite_loss=[exc.loss])
            return dict(fold=fold, status="DIVERGED", metrics={}, nonfinite_loss=exc.loss,
                        best_epoch=trainer.best_epoch, best_valid_score=trainer.best_valid_score,
                        stop_epoch=trainer.current_epoch, early_stopped=False, hit_epoch_limit=False,
                        updates_per_epoch=trainer.updates_per_epoch, _diagnostics=diagnostic)
        finally:
            trainer.tensorboard.close()


def _sampling_warnings(config, train):
    """Return one message per active warning across all FIT pools."""
    warnings = []
    if config["use_bias"] and config["loss"] in ("bpr", "softmax"):
        warnings.append("Within a query only the item bias affects the loss")
    if config["negative_sampling"]["softmax_candidates"] == "full":
        if "num_neg" in config.external_config_dict.get("negative_sampling", {}):
            warnings.append("negative_sampling.num_neg is ignored for full softmax")
        loaders = train if isinstance(train, list) else [train]
        if any(len(loader.sampler.pool) > 500 for loader in loaders):
            warnings.append("Full softmax scores a FIT pool of more than 500 items")
    return warnings


def run(model=None, dataset=None, config_file_list=None, config_dict=None, saved=True, *,
        external=False, reference=None):
    """Execute all configured folds and record the aggregate validation score.

    Args:
        model (str or type or None): Supported recommender name or class, or None for a
            configured model. Defaults to ``None``.
        dataset (str or None): Name of a local dataset, or None to use the supplied
            settings. Defaults to ``None``.
        config_file_list (sequence or None): Paths to YAML files at one priority, or None
            to skip that layer. Defaults to ``None``.
        config_dict (dict or None): Settings overriding file values, or None for no
            Python overrides. Defaults to ``None``.
        saved (bool): Save selected fold checkpoints to disk when True. Defaults to
            ``True``.
        external (bool): Ignore CLI overrides and persist split indices when True.
            Defaults to ``False``.
        reference (str or None): Use popularity for Top-N or fit_mean for rating and
            enable TEST. None trains the model. Defaults to ``None``.

    Returns:
        dict: Run metadata, per-fold records and optional final metrics.

    Raises:
        ConfigError: Configuration names or values are invalid.
        ValueError: A reference conflicts with the task or TEST is disabled for a reference.
        DivergedRun: A fold encountered a non-finite loss.
    """
    config = CARSConfig(model=model, dataset=dataset, config_file_list=config_file_list,
                        config_dict=config_dict, read_cli=not external)
    if reference is not None and (not config["evaluate_test"] or reference != (
            "popularity" if config["ranking"] else "fit_mean")):
        raise ValueError("A reference requires evaluate_test and must match the output preset")
    config.reference = reference
    config.persist_splits = external
    init_seed(config["seed"], config["reproducibility"])
    split = config["eval_args"]["split"]
    count = split["num_processes"] if "CV" in split else 1
    if config["threads_per_process"] is None:
        config["threads_per_process"] = (max(1, (os.cpu_count() or 1) // count)
                                         if "CV" in split else torch.get_num_threads())
    if "RS" in split:
        _set_threads(config["threads_per_process"])
    folder = create_run(config)
    log = folder / "run.log"
    with log_to(log, console=True) as logger:
        if config["report_uc_split"] and not config["ranking"]:
            logger.info("report_uc_split is ignored for rating")
        if config["save_per_uc_metrics"]:
            logger.warning("save_per_uc_metrics is deprecated. Use protocol_b for Top-N summary metrics.")
        sources = provenance(config)
        atomic_json(folder / "config_provenance.json", sources)
        for key, row in sorted(sources.items()):
            logger.info("effective %s=%s source=%s kind=%s", key, row["value"], row["source"], row["kind"])
        logger.info("output_preset=%s loss=%s out_activation=%s ranking=%s threshold_to_binary_label=%s",
                    config["output_preset"], config["loss"], config["out_activation"],
                    config["ranking"], config["threshold_to_binary_label"])
        logger.info("device=%s processes=%s threads=%s", config["device"], count, config["threads_per_process"])
        logger.info("seed=%s split_seed=%s", config["seed"], config["split_seed"])
        logger.info(config)
        dataset = create_dataset(config)
        if config["save_dataset"]:
            dataset.save()
        logger.info(dataset)
        parts = data_preparation(config, dataset, include_test=config["evaluate_test"])
        train, valid = parts[:2]
        sampled = config["negative_sampling"]["enabled"] and not reference
        if sampled:
            warnings = _sampling_warnings(config, train)
            for message in warnings:
                logger.warning(message)
        test = parts[2] if config["evaluate_test"] else ([None] * len(train) if isinstance(train, list) else None)
        if isinstance(train, list):
            jobs = [(t, v, config, saved, k, h) for k, (t, v, h) in enumerate(zip(train, valid, test), 1)]
            folds = _map_folds(config, jobs, logger)
        else:
            folds = [eval_folds((train, valid, config, saved, 0, test))]
        diagnostics = [row for fold in folds if (row := fold.pop("_diagnostics")) is not None]
        b_folds = [row.pop("_b") for row in folds if "_b" in row]
        limit = sum(fold["hit_epoch_limit"] for fold in folds)
        summary = {"seed": config["seed"], "split_seed": config["split_seed"],
                   "dataset": config["dataset"], "model": reference or config["model"],
                   "expected_folds": parse_fold_list(config), "folds_hitting_epoch_limit": limit,
                   "ranking": config["ranking"], "folds": folds, "run_dir": str(folder),
                   "valid_score_bigger": config["valid_metric_bigger"]}
        if sampled:
            summary.update(loss=config["loss"], warnings=warnings, negative_sampling=dict(
                config["negative_sampling"], seed_formula="SeedSequence([seed, epoch])"))
        if any(fold.get("status") == "DIVERGED" for fold in folds):
            logger.error("Run DIVERGED. Folds hitting epoch limit: %s/%s", limit, len(folds))
            summary.update(status="DIVERGED", failed=True,
                           diagnostics=report(config["diagnostics"], diagnostics, len(folds), logger))
            failure = plain(summary)
            atomic_json(folder / "summary.json", failure)
            raise DivergedRun(failure)
        metrics = {k: _mean(f["metrics"][k] for f in folds)
                   for k in folds[0]["metrics"]}
        score = _mean(f["score"] for f in folds)
        logger.info(f"Data: {config['dataset']}, best valid by {config['model']}: {metrics}")
        logger.info("Folds hitting epoch limit: %s/%s", limit, len(folds))
        summary.update(best_valid_score=score, best_valid_result=metrics)
        if "uc_split" in folds[0]:
            summary["uc_split"] = _aggregate_uc_split(folds)
        if config["evaluate_test"]:
            test_result = {k: _mean(f["test_result"][k] for f in folds)
                           for k in folds[0]["test_result"]}
            logger.info(f"TEST protocol A: {test_result}")
            write_coverage(folder, config["output_preset"], folds)
            summary["test_result"] = test_result
            if config["ranking"] and config["save_per_query_metrics"]:
                export_users(folder, folds)
            if config["protocol_b"]:
                summary["protocol_b"] = _protocol_b(b_folds, config["topk"])
                display = {k: round(x, config["metric_decimal_place"]) for k, x in summary["protocol_b"].items()}
                logger.info("TEST protocol B (CARSKit) formula=%s: %s", config["protocol_b_formula"], display)
        else:
            if config["protocol_b"]:
                summary["protocol_b_skipped"] = "evaluate_test is false"
            if external:
                write_coverage(folder, config["output_preset"], folds)
        summary["diagnostics"] = report(config["diagnostics"], diagnostics, len(folds), logger)
        atomic_json(folder / "summary.json", plain(summary))
        if reference:
            logger.info("Reference excluded from the model index")
        elif math.isfinite(score):
            update_best_log(config, log, metrics)
        else:
            logger.warning("Non-finite validation score, not eligible for best index")
    return summary


def run_experiment(config_dict, output_dir, *, reference=None):
    """Run one configuration without reading CLI arguments and persist split indices.

    This entry point disables disk checkpoints and records the trial even when
    a loss diverges. Check the returned status before comparing scores.

    Args:
        config_dict (dict): Complete experiment overrides, including model, dataset and
            output preset as needed.
        output_dir (str or Path): Root directory for a new isolated run.
        reference (str or None): Use popularity for Top-N or fit_mean for rating and
            enable TEST. None trains the model. Defaults to ``None``.

    Returns:
        dict: Fold and aggregate results with a run directory or a DIVERGED record.

    Raises:
        ConfigError: A supplied setting is invalid.
        ValueError: A reference violates the preset or TEST requirements.
    """
    options = dict(config_dict, output_dir=str(output_dir))
    try:
        summary = run(config_dict=options, saved=False, external=True, reference=reference)
    except DivergedRun as exc:
        summary = exc.summary
    write_trial(summary)
    return summary


def objective_function(config_dict=None, config_file_list=None, saved=True):
    """Run a search candidate and persist its trial record.

    Args:
        config_dict (dict or None): Settings overriding file values, or None for no
            Python overrides. Defaults to ``None``.
        config_file_list (sequence or None): Paths to YAML files at one priority, or None
            to skip that layer. Defaults to ``None``.
        saved (bool): Save selected fold checkpoints to disk when True. Defaults to
            ``True``.

    Returns:
        dict: Candidate metrics or a DIVERGED record that callers must exclude.

    Raises:
        ConfigError: Candidate settings fail validation.
    """
    try:
        return _recorded_trial(config_dict, config_file_list, saved)
    except DivergedRun as exc:
        return exc.summary


def _recorded_trial(config_dict=None, config_file_list=None, saved=True):
    """Persist the candidate and signal divergence before the search compares scores."""
    try:
        result = run(config_dict=config_dict, config_file_list=config_file_list, saved=saved)
    except DivergedRun as exc:
        write_trial(exc.summary)
        raise
    write_trial(result)
    return result


def load_data_and_model(model_file, dataset_file=None, dataloader_file=None, *, map_location="cpu"):
    """Restore the selected model and the corresponding training and validation loaders.

    Args:
        model_file (str or Path): Selected v3 fold checkpoint.
        dataset_file (str or Path or None): Trusted local dataset cache or None to
            rebuild. Defaults to ``None``.
        dataloader_file (str or Path or None): Trusted fold-loader cache or None to
            rebuild. Defaults to ``None``.
        map_location (str or torch.device): Target device for the checkpoint tensors.
            Defaults to ``'cpu'``.

    Returns:
        tuple: Configuration, model, dataset, FIT loader and VALID loader.

    Raises:
        ValueError: The checkpoint, fold or cache identity is invalid.
        ConfigError: Stored settings cannot be resolved.
    """
    obj = load_checkpoint(model_file, map_location=map_location)
    device = torch.device(map_location)
    options = dict(obj["options"], use_gpu=device.type == "cuda")
    config = CARSConfig(model=obj["model"], dataset=obj["config"]["dataset"], config_dict=options)
    for key in ("run_dir", "checkpoint_dir", "save_per_uc_folder", "tensorboard_dir"):
        config[key] = obj["config"].get(key)
    config["current_fold"] = fold = obj["fold"]
    config["device"] = device
    if fold not in parse_fold_list(config):
        raise ValueError(f"Invalid fold {fold}")
    init_seed(config["seed"], config["reproducibility"])
    dataset = load_cache(dataset_file, "dataset", config) if dataset_file else create_dataset(config)
    if dataloader_file:
        train, valid = load_split_dataloaders(dataloader_file, config)
    else:
        train, valid = data_preparation(config, dataset)
        if fold:
            train, valid = train[fold - 1], valid[fold - 1]
    init_seed(config["seed"], config["reproducibility"])
    model = get_model(config["model"])(config, train.dataset).to(device)
    model.load_state_dict(obj["state_dict"])
    model.eval()
    return config, model, dataset, train, valid
