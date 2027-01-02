"""Aggregate per-query ranking results by user, then by fold."""

from deepcarskit.config.schema import DEFAULTS

import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Dict
import json
import math


def _mean(values):
    """Average scalar metrics in source row order using binary64 and one final division.

    Within each group pandas preserves row order. User and context groups are
    sorted by key. Cross-fold callers supply the configured fold order.
    """
    numbers = tuple(map(float, values))
    return math.fsum(numbers) / len(numbers) if numbers else float("nan")


def parse_fold_list(config) -> List[int]:
    """Resolve expected fold numbers from the configured split.

    Args:
        config (CARSConfig): Resolved settings for the current dataset, model and task.

    Returns:
        list: One-based CV numbers or a single zero for a ratio split.
    """
    split_cfg = config['eval_args']['split']
    if 'CV' in split_cfg:
        return list(range(1, int(split_cfg['CV']) + 1))
    else:  # hold-out
        return [0]

def aggregate_one_csv(csv_path: Path, user_col='uid', context_col='ucid') -> Dict[str, float]:
    """Average context scores within each user before averaging users.

    Args:
        csv_path (Path): Nonempty per-query ranking CSV for one fold.
        user_col (str): Column name identifying the user. Defaults to ``'uid'``.
        context_col (str): Column name identifying the user-context query. Defaults to
            ``'ucid'``.

    Returns:
        dict: User-weighted ranking metric means for one fold.

    Raises:
        ValueError: The file or required columns are missing or empty.
    """

    if not csv_path.is_file() or not csv_path.stat().st_size:
        raise ValueError(f"Missing or empty fold CSV: {csv_path}")
    df = pd.read_csv(csv_path, dtype={user_col: str, context_col: str}, keep_default_na=False)
    if df.empty or not {user_col, context_col}.issubset(df) or df.isna().any().any() or df.eq("").any().any():
        raise ValueError(f"Invalid or empty fold CSV: {csv_path}")

    id_cols = {user_col, 'cid', context_col}
    metric_cols = [c for c in df.columns if c not in id_cols]

    if not metric_cols or not np.isfinite(df[metric_cols].to_numpy(dtype=float)).all():
        raise ValueError(f"No metric columns found in {csv_path}")

    # Step 1: UC avg
    uc_level = df.groupby([user_col, context_col], sort=True, observed=False, group_keys=True, dropna=True)[metric_cols].agg(_mean)

    # Step 2: user avg
    user_level = uc_level.groupby(user_col, sort=True, observed=False, group_keys=True, dropna=True).agg(_mean)

    # Step 3: fold avg
    return user_level.apply(_mean).to_dict()


def aggregate_folds(csv_files: List[Path], user_col='uid', context_col='ucid') -> Dict[str, float]:
    """Give each completed fold equal weight in protocol B.

    Args:
        csv_files (list): One nonempty Path per fold with the same metric columns.
        user_col (str): Column name identifying the user. Defaults to ``'uid'``.
        context_col (str): Column name identifying the user-context query. Defaults to
            ``'ucid'``.

    Returns:
        dict: Cross-fold means for the shared metric set.

    Raises:
        ValueError: A fold is unavailable or metric columns disagree.
    """
    fold_results = []
    for csv_file in csv_files:
        fold_res = aggregate_one_csv(csv_file, user_col, context_col)
        fold_results.append(fold_res)

    if not fold_results or any(set(r) != set(fold_results[0]) for r in fold_results):
        raise ValueError("Inconsistent fold metrics")
    df = pd.DataFrame(fold_results)
    return df.apply(_mean).to_dict()


def aggregate_summary(path):
    """Reconstruct capped Protocol B from one run's legacy fold records.

    The deprecated ``save_per_uc_metrics`` alias produces these tables.
    For full-truth MAP and NDCG use ``protocol_b=True`` and the default
    ``protocol_b_formula='carskit'`` during evaluation instead.

    Args:
        path (str or Path): Run summary.json containing the expected folds and file
            locations.

    Returns:
        dict or None: Aggregated ranking scores, or None when inapplicable.

    Raises:
        ValueError: Fold entries are incomplete or point outside the expected fold.
    """
    path = Path(path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not manifest["ranking"]:
        return None
    expected = manifest["expected_folds"]
    if not expected or sorted(f["fold"] for f in manifest["folds"]) != sorted(set(expected)):
        raise ValueError(f"Incomplete fold set: expected {expected}")
    files = []
    for record in manifest["folds"]:
        if "csv" not in record:
            raise ValueError(f"Missing CSV for fold {record['fold']}")
        file = (path.parent / record["csv"]).resolve()
        if file.parent != path.parent.resolve() / f"fold_{record['fold']}" or file.suffix != ".csv":
            raise ValueError(f"CSV outside current fold: {file}")
        files.append(file)
    metrics = aggregate_folds(files)
    for key in list(metrics):
        if key.startswith("precision@"):
            k = key.split("@")[1]
            if f"recall@{k}" in metrics:
                p, r = metrics[key], metrics[f"recall@{k}"]
                metrics[f"f1@{k}"] = 2 * p * r / (p + r) if p + r else 0.
    return metrics


def output_metrics_to_carskit(config, logger):
    """Log capped user-weighted ranking results from legacy fold exports.

    Args:
        config (CARSConfig): Resolved settings for the current dataset, model and task.
        logger (logging.Logger): Destination for run messages.

    Returns:
        dict or None: Protocol B results when the run is eligible.

    Raises:
        ValueError: The required fold inputs are inconsistent or missing.
    """
    if not config["ranking"] or not config.get("save_per_uc_metrics", DEFAULTS["save_per_uc_metrics"]):
        return None
    dataset, algorithm = config["dataset"], config["model"]
    final_metrics = aggregate_summary(Path(config["run_dir"]) / "summary.json")

    # Format decimal places
    metric_decimal_place = config.get('metric_decimal_place', DEFAULTS['metric_decimal_place'])
    formatted_metrics = {k: round(v, metric_decimal_place) for k, v in final_metrics.items()}

    # Determine fold info for log
    if 'CV' in config.get('eval_args', {}).get('split', {}):
        nfold = config['eval_args']['split']['CV']
        fold_info = f"{nfold} CV"
    else:
        fold_info = "hold-out split"

    # Log the final metrics in CARSKit style
    # ANSI codes
    BLUE = "\033[94m"
    RESET = "\033[0m"

    logger.info(
        f"{BLUE}Data: {dataset}, Results on {fold_info} (CARSKit): TEST by {algorithm}:{RESET} {formatted_metrics}"
    )
    return final_metrics
