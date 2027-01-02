"""Measure validation quality and report training signals without adjusting weights."""
import math

from deepcarskit.config._relevance import is_positive
import numpy as np
import torch


class NonFiniteLoss(ValueError):
    """Signal an invalid loss before applying an optimizer update."""

    def __init__(self, loss):
        """Retain the invalid training loss for the diagnostic record.

        Args:
            loss (float): Non-finite value observed before the next optimization step.
        """
        self.loss = str(loss)
        super().__init__(f"Training loss is {self.loss}")


class DivergedRun(ValueError):
    """Carry the recorded result of a run with a divergent fold."""

    def __init__(self, summary):
        """Identify the first divergent fold in the completed summary.

        Args:
            summary (dict): Completed run record containing at least one divergent fold.
        """
        self.summary = summary
        bad = next(f for f in summary["folds"] if f.get("status") == "DIVERGED")
        super().__init__(f"DIVERGED fold {bad['fold']}: Training loss is {bad['nonfinite_loss']}")


class ValidationStats:
    """Track model and fixed baseline performance on identical validation rows."""

    def __init__(self, fit):
        """Count positive FIT items once before the training loader shuffles rows.

        Args:
            fit (Dataset): FIT rows before shuffling, used for fixed baseline statistics.
        """
        self.fit = fit
        self.batches = []
        if fit.config["ranking"]:
            key = fit.config["RATING_FIELD"]
            positive = is_positive(fit.raw[key], fit.config)
            ids = fit.inter_feat[fit.iid_field][positive]
            self.popularity = torch.bincount(ids, minlength=fit.item_num).to(fit.config["device"])

    def observe(self, scores, users, items):
        """Record validation predictions or masked top-ten comparisons.

        Args:
            scores (torch.Tensor): Masked query-by-item scores or flat rating
                predictions.
            users (torch.Tensor or None): Local positive query indices, unused for
                ratings.
            items (torch.Tensor or None): Positive item IDs aligned with users, unused
                for ratings.

        Returns:
            None: Appends detached statistics for the current batch.
        """
        if not self.fit.config["ranking"]:
            self.batches.append(scores.detach().flatten())
            return
        valid = torch.isfinite(scores)
        pop = self.popularity.to(scores).expand_as(scores).masked_fill(~valid, -torch.inf)
        truth = torch.zeros_like(valid)
        truth[users, items] = True
        truth &= valid
        n = truth.sum(1)

        def recall(values):
            """Measure hits at ten against the current batch of valid positives."""
            order = values.argsort(dim=1, descending=True, stable=True)[:, :10]
            return truth.gather(1, order).sum(1).double() / n.clamp_min(1)

        count = valid.sum(1).clamp_min(1)
        clean = scores.double().masked_fill(~valid, 0)
        centered = clean - (clean.sum(1) / count).unsqueeze(1)
        std = (centered.masked_fill(~valid, 0).square().sum(1) / count).sqrt()
        self.batches.append(torch.stack([recall(scores), recall(pop), std], dim=1)[n > 0])

    def export(self, validation):
        """Compare against FIT popularity or the FIT mean rating.

        Args:
            validation (Dataset): VALID partition in prediction order.

        Returns:
            dict: Metric, model, baseline and spread, or an empty mapping without eligible
                rows.
        """
        if not self.batches:
            return {}
        values = torch.cat(self.batches).double().cpu().numpy()
        if not values.size:
            return {}
        if self.fit.config["ranking"]:
            return dict(metric="recall@10", model=float(values[:, 0].mean()),
                        baseline=float(values[:, 1].mean()), score_std=float(np.median(values[:, 2])))
        key = self.fit.config["RATING_FIELD"]
        warm = ~(validation.cold_user | validation.cold_item)
        truth = validation.raw[key].to_numpy(dtype=np.float64)[warm]
        if not truth.size:
            return {}
        mean = self.fit.raw[key].to_numpy(dtype=np.float64).mean()
        prediction = values[warm]
        return dict(metric="mae", model=float(np.abs(prediction - truth).mean()),
                    baseline=float(np.abs(mean - truth).mean()), score_std=float(values[warm].std()))


def relative_gain(first, last, bigger):
    """Express an improvement as a fraction of the absolute starting score.

    Args:
        first (float or None): Initial finite score, or None if missing.
        last (float or None): Comparison score, or None if missing.
        bigger (bool): True to maximize a ranking score, False to minimize an error.

    Returns:
        float or None: Signed gain, zero for an unchanged zero or None if undefined.
    """
    if first is None or last is None or not (math.isfinite(first) and math.isfinite(last)):
        return None
    delta = last - first if bigger else first - last
    if not first:
        return 0. if not delta else None
    return delta / abs(first)


def diagnose(options, losses, **values):
    """Test a single fold against the configured thresholds.

    Args:
        options (dict): Validated diagnostics switches and thresholds.
        losses (sequence): Training losses in epoch order.
        **values (object): Fold metrics, one-based epochs, early stopping state,
            evaluation count and baseline statistics.

    Returns:
        dict: Observations, derived changes and triggered signal names.
    """
    signals = []
    if values["best_epoch"] == values["last_epoch"] and not values["early_stopped"]:
        signals.append("epoch_limit")
    if values["early_stopped"] and values["best_epoch"] <= options["early_peak_epoch"]:
        signals.append("early_peak")
    gain = relative_gain(values["first"], values["best"], values["bigger"]) if values["evaluations"] >= 2 else None
    if gain is not None and gain < options["min_rel_improvement"]:
        signals.append("no_improvement")
    tail = losses[-max(2, math.ceil(len(losses) * options["loss_tail_frac"])):]
    drop = relative_gain(tail[0], tail[-1], False) if len(tail) >= 2 else None
    if not values["early_stopped"] and drop is not None and drop > options["loss_tail_drop"]:
        signals.append("loss_still_decreasing")
    if "model" in values:
        delta = values["model"] - values["baseline"]
        if (delta < 0 if values["metric"] == "recall@10" else delta > 0):
            signals.append("below_baseline")
        if values["score_std"] < options["collapse_std"]:
            signals.append("collapsed")
    bad = [str(x) for x in losses if not math.isfinite(x)]
    if bad:
        signals.append("diverged")
    return dict(values, relative_gain=gain, loss_tail_epochs=len(tail), loss_tail_drop=drop,
                nonfinite_loss=bad, signals=signals)


SIGNALS = {
    "early_peak": ("best epoch {best_epoch}, stopped at {last_epoch}",
                   "Try a lower 'learning_rate' or check the VALID signal."),
    "epoch_limit": ("best=last epoch {last_epoch}", "Increase 'epochs' and monitor VALID."),
    "no_improvement": ("relative gain={relative_gain:.4g}", "Check 'learning_rate' and model size."),
    "loss_still_decreasing": ("loss drop={loss_tail_drop:.4g} over {loss_tail_epochs} epochs",
                              "Try more epochs and monitor VALID."),
    "below_baseline": ("VALID {metric}={model:.6g} vs baseline={baseline:.6g}",
                       "Check model size and learning rate. This may indicate underfitting, or the "
                       "limitation of explicit-feedback training on this dataset (see README)."),
    "collapsed": ("score std={score_std:.4g}", "Check activation saturation and 'learning_rate'."),
    "diverged": ("DIVERGED train loss={nonfinite_loss}", "Reduce 'learning_rate' and check inputs."),
}


def messages(rows, total):
    """Format a separate warning for each triggered signal.

    Args:
        rows (list): Per-fold diagnostic records with fold IDs and signal names.
        total (int): Positive number of folds in this run.

    Yields:
        str: Signal, affected folds, values and suggested action.
    """
    for signal, (observation, suggestion) in SIGNALS.items():
        hits = [r for r in rows if signal in r["signals"]]
        if hits:
            kind = {"diverged": "divergence", "early_peak": "early_peak"}.get(signal, "underfitting")
            details = ", ".join(f"fold {r['fold']} " + observation.format(**r) for r in hits)
            yield f"WARNING [{kind}]: {signal} ({len(hits)}/{total} folds) {details}. {suggestion}"


def report(options, rows, total, logger):
    """Summarize signals across folds and log enabled warnings.

    Args:
        options (dict): Validated diagnostics switches and thresholds.
        rows (list): Per-fold diagnostic records with fold IDs and signal names.
        total (int): Positive number of folds in this run.
        logger (logging.Logger): Destination for run messages.

    Returns:
        dict: Enabled flag, thresholds, grouped signals and per-fold values.
    """
    groups = {}
    for row in rows:
        for signal in row["signals"]:
            groups.setdefault(signal, []).append(row["fold"])
    for message in messages(rows, total):
        logger.warning(message)
    return dict(enabled=options["enabled"], thresholds={k: v for k, v in options.items() if k != "enabled"},
                signals=groups, folds=rows)
