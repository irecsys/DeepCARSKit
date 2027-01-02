"""Build deterministic training examples from one unshuffled FIT partition."""
from collections import defaultdict
from typing import NamedTuple

import numpy as np

from deepcarskit.config._relevance import is_positive


class _Epoch(NamedTuple):
    rows: np.ndarray
    negatives: list
    low_rows: np.ndarray
    counts: dict


class NegativeSampler:
    """Index rated and positive items by raw UC or user within a single FIT fold.

    The ``negative_sampling`` options select the exclusion ``scope``,
    ``num_neg`` distinct draws per positive, ``low_rating_role`` and the
    sampled or full ``softmax_candidates`` pool. Each epoch uses a NumPy
    generator seeded by the training seed and zero-based epoch. Full
    softmax enumerates the pool without drawing. VALID and TEST rows
    never enter this index.
    """

    def __init__(self, config, fit):
        """Capture the original FIT order before any epoch shuffle.

        Args:
            config (CARSConfig): Resolved ranking settings.
            fit (Dataset): Encoded FIT rows and their aligned raw identifiers.
        """
        options = config["negative_sampling"]
        self.seed = config["seed"]
        self.num_neg = options["num_neg"]
        self.full = options["softmax_candidates"] == "full"
        self.bce = config["loss"] == "bce_logits"
        self.include_low = options["low_rating_role"] == "negative"
        users = fit.raw[fit.uid_field].tolist()
        self.keys = users if options["scope"] == "user" else list(zip(users, fit.raw[fit.ucid_field]))
        items = fit.inter_feat[fit.iid_field].cpu().numpy()
        self.pool = np.unique(items[items > 1])
        positive = is_positive(fit.raw[config["RATING_FIELD"]], config)
        self.positives = np.flatnonzero(positive)
        self.rated = defaultdict(set)
        liked = defaultdict(set)
        for key, item, label in zip(self.keys, items, positive):
            self.rated[key].add(item)
            if label:
                liked[key].add(item)
        self.low = {key: np.asarray(sorted(rated - liked[key]), dtype=np.int64)
                    for key, rated in self.rated.items()}
        self.low_rows = np.empty(0, dtype=np.int64)
        if self.bce and self.include_low:
            rows = np.flatnonzero(~positive)
            if config["model"] == "NeuMF":
                rows = [i for i in rows if items[i] not in liked[self.keys[i]]]
            self.low_rows = np.asarray(rows, dtype=np.int64)

    def sample(self, epoch):
        """Draw negatives in fixed FIT row order without using a global generator.

        Args:
            epoch (int): Zero-based training epoch.

        Returns:
            tuple: Kept positive row indices, ordered candidate arrays, BCE low
            row indices and per-epoch counts. Full softmax returns every eligible
            non-target item in ascending order.
        """
        rng = None if self.full else np.random.default_rng(np.random.SeedSequence([self.seed, epoch]))
        counts = dict(n_pos=len(self.positives), n_random_neg=0, n_observed_neg=len(self.low_rows),
                      n_short=0, n_skipped=0)
        rows, negatives = [], []
        # Keep one ordered complement per distinct key in this epoch only.
        available = {}
        for row in self.positives:
            key = self.keys[row]
            if key not in available:
                blocked = self.rated[key]
                if self.full and self.include_low:
                    blocked = blocked.difference(self.low[key])
                keep = np.ones(len(self.pool), dtype=bool)
                keep[np.searchsorted(self.pool, list(blocked))] = False
                available[key] = self.pool[keep]
            pool = available[key]
            if self.full:
                selected = pool
            else:
                m = min(self.num_neg, len(pool))
                counts["n_short"] += int(m < self.num_neg)
                counts["n_random_neg"] += m
                selected = rng.choice(pool, size=m, replace=False) if m else pool[:0]
            if self.include_low and not self.bce:
                counts["n_observed_neg"] += len(self.low[key])
                if not self.full and len(self.low[key]):
                    selected = np.concatenate((selected, self.low[key]))
            if not self.bce and not len(selected):
                counts["n_skipped"] += 1
                continue
            rows.append(row)
            negatives.append(selected)
        return _Epoch(np.asarray(rows, dtype=np.int64), negatives, self.low_rows, counts)
