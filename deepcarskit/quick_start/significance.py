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
        selected = loader.query_rows
        metrics = (evaluator._per_query(struct) if selected else
                   {f"{m}@{k}": [] for m in evaluator.metrics for k in config["topk"]})
        queries = keys.iloc[selected].assign(truth_size=[len(x) for x in loader.positives],
                                             candidates=[data.item_num - 2 - len(x) for x in loader.history],
                                             uc_type=["old" if h else "new" for h in loader.history],
                                             **metrics)
        _write(folder / "test_per_query.csv.gz", queries, "One eligible UC per fold. " + RANKING)
        _write(folder / "test_skipped.csv.gz", keys.iloc[loader.skipped_rows].assign(
            uc_type=loader.skipped_types, skip_reason=loader.skip_reasons),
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


def _aggregate_uc_split(folds):
    """Pool query counts and average each group's metrics over nonempty folds."""
    result = {}
    for stage in folds[0]["uc_split"]:
        groups = [f["uc_split"][stage] for f in folds]
        total = sum(g["count"] for pair in groups for g in pair.values())
        result[stage] = {}
        for name in ("old", "new"):
            used = [pair[name] for pair in groups if pair[name]["count"]]
            count = sum(g["count"] for g in used)
            metrics = {k: _mean(g["metrics"][k] for g in used) for k in used[0]["metrics"]} if used else {}
            result[stage][name] = dict(count=count, share=count / total if total else 0.,
                                       folds=len(used), metrics=metrics)
    return result


def _protocol_b_fold(evaluator, struct):
    """Reduce unrounded TEST metrics over raw-user groups, with one vote per user."""
    if struct is None:
        return {f"{m}@{k}": 0. for m in evaluator.metrics for k in evaluator.config["topk"]}
    metrics = evaluator._per_query(struct, formula=evaluator.config["protocol_b_formula"])
    # data.uid is factorized from raw IDs in the loader, including for cold users.
    users = struct.get("data.uid").detach().cpu().numpy().reshape(-1)
    return pd.DataFrame(metrics).groupby(users, sort=True).agg(_mean).apply(_mean).to_dict()


def _protocol_b(folds, topk):
    """Combine the user-weighted fold means and derive F1 from aggregate P and R."""
    result = {key: _mean(row[key] for row in folds) for key in folds[0]}
    for k in topk:
        if f"precision@{k}" in result and f"recall@{k}" in result:
            p, r = result[f"precision@{k}"], result[f"recall@{k}"]
            result[f"f1@{k}"] = 2 * p * r / (p + r) if p + r else 0.
    return result


def export_users(folder, folds):
    """Write per-user averages of Protocol A query columns, independent of reporting.

    Args:
        folder (Path): Existing run directory.
        folds (list): Fold records in evaluation order.

    Returns:
        None: Writes the paired TEST user table.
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
