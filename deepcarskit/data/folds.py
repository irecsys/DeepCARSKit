"""Partition raw rows, fit transforms on FIT and measure held-out coverage."""
import copy
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from deepcarskit._vendor.recbole.utils import FeatureType


def encode_fold(data, fit, *held):
    """Fit vocabularies, fill values and normalization on training rows only.

    Args:
        data (Dataset): Filtered raw interactions with split settings.
        fit (DataFrame): Nonempty training rows used to fit all transforms.
        *held (DataFrame): Validation and optional test rows in output order.

    Returns:
        list: Encoded dataset copies in FIT, then held-out order.

    Raises:
        ValueError: FIT is empty, a reserved ID occurs or a column type is unsupported.
    """
    config = data.config
    if fit.empty:
        raise ValueError("Cannot fit transforms on an empty training fold")
    tokens, ids, fills, scales = {}, {}, {}, {}
    target = config["LABEL_FIELD"] if config["ranking"] else config["RATING_FIELD"]
    for key in fit:
        if data.field2type[key] == FeatureType.TOKEN:
            values = list(pd.unique(fit[key].dropna()))
            if "[PAD]" in values or "[UNK]" in values:
                raise ValueError(f"Reserved token in {key}")
            tokens[key] = np.asarray(["[PAD]", "[UNK]"] + values, dtype=object)
            ids[key] = {v: i for i, v in enumerate(tokens[key])}
        elif data.field2type[key] == FeatureType.FLOAT:
            series = fit[key].astype(np.float64)
            # Sum non-missing binary64 values in FIT row order, then divide once.
            observed = series.dropna()
            fills[key] = math.fsum(observed) / len(observed) if len(observed) else 0.
            if key != target and (config["normalize_all"] or key in (config["normalize_field"] or [])):
                values = series.fillna(fills[key])
                scales[key] = (float(values.min()), float(values.max()))
        else:
            raise ValueError(f"Expected token or float column: {key}")

    def transform(raw):
        """Apply the frozen training transforms while retaining raw query keys."""
        part = copy.copy(data)
        part.raw = raw.reset_index(drop=True).copy()
        rating = config["RATING_FIELD"]
        part.rating_range = (float(fit[rating].min()), float(fit[rating].max()))
        part.raw[rating] = part.raw[rating].astype(np.float64).fillna(fills[rating])
        part.field2type = data.field2type.copy()
        part.field2source = data.field2source.copy()
        part.field2seqlen = data.field2seqlen.copy()
        part.field2id_token, part.field2token_id = tokens, ids
        part.fill_values, part.normalization = fills, scales
        frame = part.raw.copy()
        for key, vocab in ids.items():
            frame[key] = frame[key].astype(object).map(vocab).fillna(1).astype("int64")
        part.unseen_context = {k: int(frame[k].eq(1).sum()) for k in data.context_dims}
        part.cold_user = frame[data.uid_field].eq(1).to_numpy()
        part.cold_item = frame[data.iid_field].eq(1).to_numpy()
        for key, fill in fills.items():
            frame[key] = frame[key].astype(np.float64).fillna(fill)
        if config["ranking"]:
            rating = config["RATING_FIELD"]
            threshold = np.float64(config["threshold"][rating])
            values = frame[rating]
            label = config["LABEL_FIELD"]
            part.set_field_property(label, FeatureType.FLOAT, data.field2source[rating], 1)
            frame[label] = (values >= threshold).astype(float)
        for key, (lo, hi) in scales.items():
            frame[key] = (frame[key] - lo) / (hi - lo) if hi > lo else 0.
        part.inter_feat = part._dataframe_to_interaction(frame)
        return part

    return [transform(raw) for raw in (fit,) + held]


def outer_indices(data):
    """Assign raw row positions to seeded outer folds.

    Args:
        data (Dataset): Filtered raw interactions with split settings.

    Returns:
        list: Pairs of training and holdout indices, one per outer split.

    Raises:
        ValueError: Grouping is unsupported for the split.
    """
    args = data.config["eval_args"]
    split, frame = args["split"], data.inter_feat
    seed = data.config["split_seed"]
    groups = frame.groupby(data.uid_field, sort=True, observed=False, group_keys=True, dropna=True).indices
    data.singleton_users = sum(len(g) == 1 for g in groups.values())
    data.logger.info(f"Users with one record: {data.singleton_users}")
    protocol = args["group_by"]
    if protocol == "cold_user":
        if "CV" not in split:
            raise ValueError("cold_user requires CV")
        return list(GroupKFold(split["CV"]).split(frame, groups=frame[data.uid_field]))
    if protocol not in ("user", None, "none"):
        raise ValueError("group_by must be user, cold_user or none")
    rng = np.random.RandomState(seed)
    if protocol != "user":
        groups = {None: frame.index.to_numpy()}
    n = split.get("CV", 1)
    assignment = np.full(len(frame), -1, dtype=np.int64)
    for group in groups.values():
        if len(group) == 1:
            continue
        if args["order"] == "TO" and "RS" in split:
            order = frame.loc[group].sort_values(data.time_field, kind="stable").index.to_numpy()
        else:
            order = rng.permutation(group)
        if "CV" in split:
            assignment[order] = (np.arange(len(order), dtype=np.int64) + rng.randint(n)) % n
        else:
            ratio = split["RS"][1] / sum(split["RS"])
            count = min(len(order) - 1, max(1, int(len(order) * ratio)))
            assignment[order[-count:]] = 0
    return [(np.flatnonzero(assignment != k), np.flatnonzero(assignment == k)) for k in range(n)]


def inner_indices(data, train, fold):
    """Draw VALID from outer training rows while protecting FIT coverage.

    Args:
        data (Dataset): Filtered raw interactions with split settings.
        train (array-like): Outer training row positions.
        fold (int): Fold number, starting at one for cross-validation.

    Returns:
        tuple: FIT frame, VALID frame and counts of draws and skips.
    """
    frame = data.inter_feat.iloc[train]
    config = data.config
    args = config["eval_args"]
    strategy = args["valid_strategy"]
    rng = np.random.RandomState(config["split_seed"] + fold)
    rating = config["RATING_FIELD"]
    values = data.inter_feat[rating].to_numpy(dtype=np.float64)
    threshold = np.float64(config["threshold"][rating])
    groups = frame.groupby(data.uid_field, sort=True, observed=False, group_keys=True, dropna=True).groups
    protected = [data.uid_field, data.iid_field, *data.context_dims, config["CONTEXT_SITUATION_FIELD"]]
    remaining = [(data.inter_feat[key].to_numpy(), Counter(frame[key])) for key in protected]
    selected, chosen = [], set()
    counts = dict(valid_strategy=strategy, positive_rows=0, rating_rows=0,
                  eligibility_skips=0, redraw_skips=0, redraws=0)
    for kind in ("positive", "rating"):
        for name in ("eligibility_skips", "redraw_skips", "redraws"):
            counts[kind + "_" + name] = 0

    def draw(kind, minimum, ratio=False):
        """Sample eligible user records with a bounded pass over shuffled candidates."""
        def count(name, n=1):
            """Record a draw or skip in the per-fold counters."""
            counts[name] += n
            counts[kind + "_" + name] += n

        for ids in groups.values():
            n = len(ids)
            if n < minimum:
                count("eligibility_skips")
                continue
            wanted = min(n - 1, max(1, int(n * args["valid_ratio"]))) if ratio else 1
            pool = [i for i in ids if i not in chosen and (kind == "rating" or values[i] >= threshold)]
            count("eligibility_skips", max(0, wanted - len(pool)))
            needed = min(len(pool), wanted)
            # Uniform sampling without replacement. Never trade away FIT support.
            while needed and pool:
                j = rng.randint(len(pool))
                pool[j], pool[-1] = pool[-1], pool[j]
                row = pool.pop()
                if any(freq[column[row]] <= 1 for column, freq in remaining):
                    count("redraws")
                    continue
                for column, freq in remaining:
                    freq[column[row]] -= 1
                chosen.add(row)
                selected.append(row)
                counts[kind + "_rows"] += 1
                needed -= 1
            count("redraw_skips", needed)

    if strategy == "ratio":
        draw("positive" if config["ranking"] else "rating", 2, ratio=True)
    else:
        if strategy in ("positive_loo", "positive_plus_rating"):
            draw("positive", 2)
        if strategy == "rating_loo" or (strategy == "positive_plus_rating" and not config["ranking"]):
            draw("positive" if config["ranking"] else "rating", 2 if strategy == "rating_loo" else 3)
    return frame.drop(index=selected), data.inter_feat.loc[selected], counts


def _evaluated(part):
    """Align coverage with ranking's warm positive queries or warm rating errors."""
    if part.config["ranking"]:
        key = part.config["RATING_FIELD"]
        return part.raw.loc[~part.cold_item & part.raw[key].astype(np.float64).ge(np.float64(part.config["threshold"][key]))]
    return part.raw.loc[~(part.cold_user | part.cold_item)]


def _valid_coverage(fit, valid, test, report):
    """Add user, query, condition and situation coverage to the report."""
    a, b = _evaluated(valid), _evaluated(test)
    users = a[fit.uid_field].nunique()
    outer = len(fit.raw) + len(valid.raw)
    report.update(outer_records=outer, valid_record_share=len(valid.raw) / outer,
                  valid_records=len(valid.raw), evaluated_valid_users=users,
                  evaluated_valid_users_share=users / report["total_users"],
                  evaluated_valid_records=len(a), evaluated_valid_queries=a[fit.ucid_field].nunique(),
                  evaluated_test_records=len(b))
    for name, key in (("users", fit.uid_field), ("ucs", fit.ucid_field),
                      ("situations", fit.config["CONTEXT_SITUATION_FIELD"])):
        observed = set(b[key])
        covered = len(observed.intersection(a[key]))
        report["evaluated_test_" + name] = len(observed)
        report["evaluated_test_" + name + "_covered"] = covered
        report["evaluated_test_" + name + "_covered_share"] = covered / len(observed) if observed else None
    conditions = report["test_condition_values"] = {}
    for dim in fit.context_dims:
        observed, seen = set(b[dim]), set(a[dim])
        missing = sorted(set(test.raw[dim]) - seen)
        conditions[dim] = dict(covered=len(observed & seen), total=len(observed), missing_in_valid=missing)
    if not fit.config["ranking"]:
        key = fit.config["RATING_FIELD"]
        for name, part in (("valid", valid), ("fit", fit)):
            threshold = np.float64(fit.config["threshold"][key])
            report[name + "_positive_share"] = float(part.raw[key].astype(np.float64).ge(threshold).mean()) if len(part.raw) else None
            report[name + "_rating_distribution"] = {
                str(value): int(n) for value, n in part.raw[key].value_counts().sort_index().items()}
        report["positive_share_delta_pp"] = (
            100 * (report["valid_positive_share"] - report["fit_positive_share"]) if len(valid.raw) else None)


def coverage(fit, valid, test):
    """Measure coverage on the rows eligible for the selected task.

    Args:
        fit (Dataset): Encoded training partition.
        valid (Dataset): Encoded validation partition.
        test (Dataset): Encoded test partition from the same fold.

    Returns:
        dict: Fold counts, shares and context coverage diagnostics.
    """
    report = {"singleton_users": fit.singleton_users, "merged_duplicates": fit.merged_duplicates,
              "unseen_context": test.unseen_context, "unseen_valid_context": valid.unseen_context}
    report["warm_candidates"] = int(fit.raw[fit.iid_field].nunique())
    report["cold_test_users"] = int(test.raw.loc[test.cold_user, test.uid_field].nunique())
    unseen = np.zeros(len(test.raw), dtype=bool)
    for key in fit.context_dims:
        unseen |= test.inter_feat[key].eq(1).numpy()
    report["unseen_context_records"] = int(unseen.sum())
    for name, key in (("users", fit.uid_field), ("ucs", fit.ucid_field)):
        a, b, c = (set(part.raw[key]) for part in (fit, valid, test))
        report.update({
            f"outer_{name}": len(a | b), f"total_{name}": len(a | b | c),
            f"fit_{name}": len(a), f"valid_{name}": len(b), f"test_{name}": len(c),
            f"valid_{name}_share": len(b) / len(a | b) if a or b else None,
            f"test_{name}_covered": len(b & c),
            f"test_{name}_covered_share": len(b & c) / len(c) if c else None,
        })
    _valid_coverage(fit, valid, test, report)
    return report


def _split_counts(data, fit, valid, held):
    """Count eligible users from split indices, without encoding or scoring held rows."""
    raw, uid, iid = data.inter_feat, data.uid_field, data.iid_field
    warm = raw[iid].isin(fit.raw[iid]).to_numpy(copy=True)
    if data.config["ranking"]:
        rating = data.config["RATING_FIELD"]
        values = raw[rating].astype(np.float64).fillna(fit.fill_values[rating])
        warm &= values.ge(np.float64(data.config["threshold"][rating])).to_numpy()
    else:
        warm &= raw[uid].isin(fit.raw[uid]).to_numpy()
    observed = set(raw[uid].to_numpy()[held[warm[held]]])
    eligible = _evaluated(valid)
    covered = len(observed.intersection(eligible[uid]))
    return dict(valid_records=len(valid.raw), evaluated_valid_queries=eligible[valid.ucid_field].nunique(),
                evaluated_holdout_users=len(observed), evaluated_holdout_users_covered=covered,
                evaluated_holdout_users_covered_share=covered / len(observed) if observed else None)


def build_folds(data):
    """Encode each fold independently and optionally persist the row indices.

    Args:
        data (Dataset): Filtered raw interactions with split settings.

    Returns:
        dict or list: One-based CV partitions or the only RS partition list.

    Raises:
        ValueError: The split is unsupported or FIT cannot be encoded.
    """
    folds = {}
    cv = "CV" in data.config["eval_args"]["split"]
    persist = getattr(data.config, "persist_splits", False)
    indices = {}
    for k, (train, test) in enumerate(outer_indices(data), 1):
        fit, valid, counts = inner_indices(data, train, k)
        extra = (data.inter_feat.iloc[test],) if data.config["evaluate_test"] else ()
        parts = encode_fold(data, fit, valid, *extra)
        for part, stage in zip(parts, ("FIT", "VALID", "TEST")):
            part.stage = stage
        if extra:
            parts[-1].coverage = {**coverage(*parts), **counts}
        folds[k] = parts
        if persist:
            if not extra:
                parts[1].split_counts = _split_counts(data, *parts, test)
            for part, rows in zip(parts, (fit, valid) + extra):
                indices[f"fold_{k if cv else 0}_{part.stage.lower()}"] = rows.index.to_numpy(dtype=np.int64)
    if persist:
        np.savez_compressed(Path(data.config["run_dir"]) / "splits.npz", size=len(data.inter_feat),
                            split_seed=data.config["split_seed"], **indices)
    return folds if cv else folds[1]
