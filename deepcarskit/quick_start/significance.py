"""Export paired ranking observations and record-level rating predictions."""
import gzip
from pathlib import Path

import numpy as np
import pandas as pd

from .utils import _mean


RANKING = ("Metrics at K use warm truth, stable FIT item order and zeros for missing ranks. "
           "Precision uses K, recall uses truth size, NDCG uses ideal DCG, MRR uses the "
           "first hit, MAP uses min(K, truth size), hit means any hit. F1 is derived "
           "from aggregate precision and recall.")


def _write(path, frame, description):
    """Write a compressed CSV preceded by one line of metric definitions."""
    with gzip.open(path, "wt", newline="", encoding="utf-8") as out:
        out.write("# Raw IDs and conditions. Seeds identify split and training. " + description + "\n")
        frame.to_csv(out, index=False, float_format="%.17g")


def _keys(config, data):
    """Attach raw identifiers and run metadata to each output row."""
    fields = {data.uid_field: "user_id", config["CONTEXT_SITUATION_FIELD"]: "contexts",
              data.ucid_field: "uc_id"}
    if not config["ranking"]:
        fields[data.iid_field] = "item_id"
    return data.raw[[*fields, *data.context_dims]].rename(columns=fields).assign(
        dataset=config["dataset"], model=config.reference or config["model"], task=config["output_preset"],
        run_id=Path(config["run_dir"]).name, seed=config["seed"], split_seed=config["split_seed"],
        fold=config["current_fold"])


def export_rows(config, evaluator, struct, loader):
    """Save unrounded TEST observations and reasons for excluded records.

    Args:
        config (CARSConfig): Resolved settings for the current dataset, model and task.
        evaluator (Evaluator): Task evaluator configured for the current fold.
        struct (DataStruct): Collected scores or ranking hits in loader order.
        loader (DataLoader): TEST batches with raw keys and encoded features.

    Returns:
        None: Writes ranking query and skip tables or prediction and error tables.
    """
    data = loader.dataset
    folder = Path(config["run_dir"]) / f"fold_{config['current_fold']}"
    keys = _keys(config, data)
    rating = config["RATING_FIELD"]
    if config["ranking"]:
        selected, skipped, reasons = [], [], []
        positive = data.raw[rating].to_numpy(dtype=np.float64) >= np.float64(config["threshold"][rating])
        for indices in keys.groupby("uc_id", sort=False, observed=False, group_keys=True, dropna=True).indices.values():
            if (positive[indices] & ~data.cold_item[indices]).any():
                selected.append(indices[0])
            else:
                skipped.append(indices[0])
                reasons.append("cold_positives_only" if positive[indices].any() else "no_positive")
        metrics = (evaluator._per_query(struct) if selected else
                   {f"{m}@{k}": [] for m in evaluator.metrics for k in config["topk"]})
        queries = keys.iloc[selected].assign(truth_size=[len(x) for x in loader.positives],
                                             candidates=[data.item_num - 2 - len(x) for x in loader.history],
                                             **metrics)
        _write(folder / "test_per_query.csv.gz", queries, "One eligible UC per fold. " + RANKING)
        _write(folder / "test_skipped.csv.gz", keys.iloc[skipped].assign(skip_reason=reasons),
               "No positive record or only cold positive items.")
        return

    raw = struct.get("rec.score").detach().cpu().numpy().reshape(-1).astype(np.float64)
    warm = ~(data.cold_user | data.cold_item)
    reported = np.clip(raw, *data.rating_range)
    truth = data.raw[rating].to_numpy(dtype=np.float64)
    error = np.where(warm, reported - truth, np.nan)
    frame = keys.assign(rating=truth, raw_prediction=raw, reported_prediction=reported,
                        absolute_error=np.abs(error), squared_error=np.square(error), warm=warm.astype(int))
    _write(folder / "test_predictions.csv.gz", frame, "Reported scores clip to FIT range. "
           "Errors use reported minus true rating. Only warm users and items have errors.")
    summary = []
    for indices in keys.groupby("uc_id", sort=False, observed=False, group_keys=True, dropna=True).indices.values():
        values = error[indices[warm[indices]]]
        summary.append((indices[0], len(values), np.abs(values).mean() if values.size else None,
                        np.sqrt(np.square(values).mean()) if values.size else None))
    indices, n, mae, rmse = zip(*summary) if summary else ((), (), (), ())
    frame = keys.iloc[list(indices)].drop(columns="item_id").assign(n=list(n), mae=list(mae), rmse=list(rmse))
    _write(folder / "test_per_uc_errors.csv.gz", frame, "Warm count, mean absolute error and "
           "root mean squared error per UC. Errors blank for zero warm records.")


def export_users(folder, folds):
    """Aggregate queries within users and then average users within each fold.

    Args:
        folder (Path): Existing run directory.
        folds (list): Fold records in evaluation order.

    Returns:
        dict: Protocol B means over folds and F1 from aggregate precision and recall.
    """
    tables = []
    group = ["dataset", "model", "task", "run_id", "split_seed", "seed", "fold", "user_id"]
    for record in folds:
        path = folder / f"fold_{record['fold']}/test_per_query.csv.gz"
        # Parse the exported 17-digit fields once, without pandas' float parser.
        queries = pd.read_csv(path, skiprows=1, keep_default_na=False, dtype=str)
        metrics = [key for key in queries if "@" in key]
        queries["fold"] = queries["fold"].astype(np.int64)
        for key in metrics:
            queries[key] = queries[key].map(float)
        table = queries.groupby(group, as_index=False, sort=True, observed=False,
                                group_keys=True, dropna=True)[metrics].agg(_mean)
        tables.append(table)
    users = pd.concat(tables, ignore_index=True)
    _write(folder / "test_per_user.csv.gz", users, "Protocol B averages UCs per user per fold. " + RANKING)
    values = users.groupby("fold", sort=True, observed=False, group_keys=True, dropna=True)[metrics].agg(_mean)
    values = values.reindex([r["fold"] for r in folds], fill_value=0.)
    result = values.apply(_mean).to_dict()
    for key in metrics:
        other = key.replace("precision@", "recall@")
        if other != key and other in result:
            p, r = result[key], result[other]
            result[key.replace("precision@", "f1@")] = 2 * p * r / (p + r) if p + r else 0.
    return result
