"""Measure rating errors on warm rows and global AUC on raw scores."""
import warnings

from deepcarskit.config._relevance import is_positive
import numpy as np
from sklearn.metrics import roc_auc_score


def _errors(predictions, truth):
    """Compute mean absolute and root mean squared error on aligned warm rows."""
    err = predictions - truth
    return dict(mae=float(np.abs(err).mean()) if err.size else float("nan"),
                rmse=float(np.sqrt(np.square(err).mean())) if err.size else float("nan"))


def rating_metrics(dataset, predictions, threshold, *, clipped_info=None):
    """Compute warm MAE and RMSE and threshold-based AUC across the whole fold.

    Only TEST errors use clipping to the FIT rating range. AUC always uses raw
    scores and is undefined for a single class.

    Args:
        dataset (Dataset): VALID or TEST rows with cold masks, raw ratings and FIT range.
        predictions (array-like): One raw prediction per row in dataset order.
        threshold (float): Rating cutoff. The dataset selects strict or inclusive comparison.
        clipped_info (dict or None): Optional destination for diagnostic clipped VALID
            errors. Defaults to ``None``.

    Returns:
        tuple: Metric dictionary and a breakdown of warm and cold records.

    Raises:
        ValueError: Prediction and record counts differ.
    """
    values = np.asarray(predictions, dtype=np.float64).reshape(-1)
    ratings = dataset.raw[dataset.config["RATING_FIELD"]].to_numpy(dtype=np.float64)
    if len(values) != len(ratings):
        raise ValueError("Prediction count does not match evaluation records")
    user, item = dataset.cold_user, dataset.cold_item
    warm = ~(user | item)
    counts = dict(n_test=len(values), warm_test_ratings=int(warm.sum()),
                  cold_user_only=int((user & ~item).sum()), cold_item_only=int((item & ~user).sum()),
                  both_cold=int((user & item).sum()))
    prediction, truth = values[warm], ratings[warm]
    if getattr(dataset, "stage", "TEST") == "VALID":
        if clipped_info is not None:
            clipped_info.update(_errors(np.clip(prediction, *dataset.rating_range), truth))
    else:
        prediction = np.clip(prediction, *dataset.rating_range)
    errors = _errors(prediction, truth)
    labels = is_positive(ratings, dataset.config, cutoff=threshold)
    if np.unique(labels).size < 2:
        warnings.warn("AUC undefined with only one class in the fold", UserWarning, stacklevel=2)
        auc = float("nan")
    else:
        auc = float(roc_auc_score(labels, values))
    return dict(errors, auc=auc), counts
