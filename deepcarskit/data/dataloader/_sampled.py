"""Epoch-local training batches. The source FIT interaction always stays in order."""
import math

import numpy as np
import torch

from deepcarskit._vendor.recbole.data.interaction import Interaction
from deepcarskit.data.negative_sampler import NegativeSampler


class _SampledLoader:
    """Shuffle BCE rows or groups of one positive and its valid competitors."""

    def __init__(self, config, dataset, sampler=None, shuffle=False):
        self.config = config
        self.dataset = dataset
        self.shuffle = shuffle
        self.batch_size = self.step = config["train_batch_size"]
        self.sampler = NegativeSampler(config, dataset)
        self.plan = self.units = None

    def __getstate__(self):
        # Cache only the FIT index. Never serialize sampled candidates or permutations.
        return dict(self.__dict__, plan=None, units=None)

    @property
    def counts(self):
        return self.plan.counts

    def set_epoch(self, epoch):
        """Regenerate the unshuffled training units for this epoch."""
        self.plan = plan = self.sampler.sample(epoch)
        if self.sampler.bce:
            lengths = np.fromiter(map(len, plan.negatives), dtype=np.int64) + 1
            indices = np.concatenate((np.repeat(plan.rows, lengths), plan.low_rows))
            self.units = self.dataset.inter_feat[torch.from_numpy(indices)]
            items = self.units[self.dataset.iid_field]
            labels = torch.zeros(len(items), dtype=torch.float32)
            starts = torch.from_numpy(lengths.cumsum() - lengths)
            labels[starts] = 1.
            random_rows = labels == 0
            random_rows[int(lengths.sum()):] = False
            if plan.negatives:
                items[random_rows] = torch.from_numpy(np.concatenate(plan.negatives))
            self.units[self.config["LABEL_FIELD"]] = labels
        else:
            self.units = Interaction({"index": torch.arange(len(plan.rows))})

    def __len__(self):
        if self.plan is None:
            self.set_epoch(0)
        return math.ceil(len(self.units) / self.step)

    def __iter__(self):
        if self.plan is None:
            self.set_epoch(0)
        if self.shuffle:
            self.units.shuffle()
        for start in range(0, len(self.units), self.step):
            units = self.units[start:start + self.step]
            if self.sampler.bce:
                yield units
                continue
            indices = units["index"].numpy()
            batch = self.dataset.inter_feat[torch.from_numpy(self.plan.rows[indices])]
            groups = [self.plan.negatives[i] for i in indices]
            # Column zero is always the target. Leave PAD outside the valid set.
            items = np.zeros((len(groups), 1 + max(map(len, groups))), dtype=np.int64)
            items[:, 0] = batch[self.dataset.iid_field].numpy()
            for row, negatives in enumerate(groups):
                items[row, 1:1 + len(negatives)] = negatives
            batch["_ns_items"] = torch.from_numpy(items)
            batch["_ns_valid"] = batch["_ns_items"] > 1
            yield batch
