"""One positive-label rule for raw ratings across the data and evaluation paths."""
import numpy as np


def is_positive(ratings, config, cutoff=None):
    """Compare in binary64, including the boundary unless strict mode is enabled."""
    threshold = config.get("threshold", {})
    value = np.float64(threshold[config["RATING_FIELD"]] if cutoff is None else cutoff)
    values = np.asarray(ratings, dtype=np.float64)
    return values > value if threshold.get("strict", False) else values >= value
