"""Compute unrounded protocol A metrics and per-query records for protocol B."""
import numpy as np
import pandas as pd
from deepcarskit._vendor.recbole.evaluator.register import metrics_dict

from .protocol import rating_metrics


class Evaluator:
    """Aggregate ranking queries equally or compute stage-specific rating metrics."""
    def __init__(self, config):
        """Resolve the configured metric names through the RecBole registry.

        Args:
            config (CARSConfig): Resolved settings for the current dataset, model and
                task.
        """
        self.config = config
        self.clipped_valid = {}
        self.metrics = [name.lower() for name in config["metrics"]]
        self.metric_class = {k: metrics_dict[k](config) for k in self.metrics}

    def _per_query(self, data, *, formula="recbole"):
        """Compute full-precision ranking metrics at each cutoff before aggregation."""
        results = {}
        top = data.get("rec.topk").detach().cpu().numpy()
        hits, lengths = top[:, :-1].astype(bool), top[:, -1]
        for name, metric in self.metric_class.items():
            if name in ("hit", "mrr", "precision"):
                values = metric.metric_info(hits)
            elif name in ("recall", "map", "ndcg"):
                values = metric.metric_info(hits, lengths)
            else:
                raise ValueError(f"Unsupported per-UC metric: {name}")
            for k in self.config["topk"]:
                results[f"{name}@{k}"] = values[:, k - 1].astype(np.float64)
        if formula == "carskit":
            # Only truth sets longer than K have different denominators.
            for k in self.config["topk"]:
                long = lengths > k
                if not long.any():
                    continue
                selected = hits[long, :k]
                if "map" in self.metric_class:
                    precision = selected.cumsum(axis=1) / np.arange(1, k + 1)
                    results[f"map@{k}"][long] = (precision * selected).cumsum(axis=1)[:, -1] / lengths[long]
                if "ndcg" in self.metric_class:
                    discounts = 1. / np.log2(np.arange(2, lengths[long].max() + 2))
                    dcg = (selected * discounts[:k]).cumsum(axis=1)[:, -1]
                    results[f"ndcg@{k}"][long] = dcg / discounts.cumsum()[lengths[long] - 1]
        return results

    def evaluate(self, dataobject, dataset=None):
        """Apply the selected task protocol without rounding the selection score.

        Args:
            dataobject (DataStruct): Collected scores, labels or ranked hits for a single
                stage.
            dataset (Dataset or None): Encoded partition with raw truth, required for
                ratings. Defaults to ``None``.

        Returns:
            dict: Metric names and scores, including F1 when both components are available.

        Raises:
            ValueError: The metric is unsupported or prediction and record counts differ.
        """
        if not self.config["ranking"]:
            threshold = self.config["threshold"][self.config["RATING_FIELD"]]
            predictions = dataobject.get("rec.score").detach().cpu().numpy()
            self.clipped_valid.clear()
            result, self.counts = rating_metrics(dataset, predictions, threshold,
                                                 clipped_info=self.clipped_valid)
            return {name: result[name] for name in self.metrics}
        return self._ranking_means(self._per_query(dataobject))

    def _uc_split(self, struct, history):
        """Read the selected evaluation once, using the actual stage masks."""
        old = np.asarray([bool(items) for items in history], dtype=bool)
        metrics = self._per_query(struct) if old.size else {}
        result = {}
        for name, mask in (("old", old), ("new", ~old)):
            count = int(mask.sum())
            scores = self._ranking_means({k: v[mask] for k, v in metrics.items()}) if count else {}
            result[name] = dict(count=count, share=count / len(old) if old.size else 0., metrics=scores)
        return result

    def _ranking_means(self, metrics):
        """Average Protocol A columns and derive F1 for the selected population."""
        result = {k: float(v.mean()) for k, v in metrics.items()}
        if {"precision", "recall"}.issubset(self.metrics):
            for k in self.config["topk"]:
                p, r = result[f"precision@{k}"], result[f"recall@{k}"]
                result[f"f1@{k}"] = 2 * p * r / (p + r) if p + r else 0.
        return result

    def evaluate_per_uc(self, dataobject, save_path=None):
        """Export protocol A ranking observations with their grouping keys.

        Args:
            dataobject (DataStruct): Collected scores, labels or ranked hits for a single
                stage.
            save_path (str or Path or None): CSV destination, or None for in-memory
                results only. Defaults to ``None``.

        Returns:
            list: One dictionary of IDs and metrics per eligible query.

        Raises:
            ValueError: A metric lacks a per-query implementation.
        """
        columns = {key: dataobject.get("data." + key).detach().cpu().numpy().reshape(-1)
                   for key in ("uid", "cid", "ucid")}
        frame = pd.DataFrame({**columns, **self._per_query(dataobject)})
        if save_path is not None:
            frame.to_csv(save_path, index=False)
        return frame.to_dict("records")
