# @Time   : 2021/12
# @Author : Yong Zheng
# @Notes  : added LabledDataSortEvalDataLoader for context-aware ranking evaluations

"""Group labeled records by raw user and situation for full-sort evaluation."""

from deepcarskit.config._relevance import is_positive
import pandas as pd
import torch

from deepcarskit._vendor.recbole.data.dataloader.general_dataloader import FullSortEvalDataLoader
from deepcarskit._vendor.recbole.data.interaction import Interaction
from logging import getLogger

class FullSortEvalDataLoader(FullSortEvalDataLoader):
    """Accept the CARS history argument alongside the RecBole full-sort interface."""
    def __init__(self, config, dataset, sampler, shuffle=False, used_ids=None):
        """Delegate batching and history handling to RecBole.

        Args:
            config (CARSConfig): Resolved settings for the current dataset, model and
                task.
            dataset (Dataset): Dataset supplying the field schema and FIT vocabulary.
            sampler (Sampler or None): RecBole sampler, normally absent for labeled
                evaluation.
            shuffle (bool): Request shuffling. Labeled evaluation preserves query order.
                Defaults to ``False``.
            used_ids (Mapping or None): Item IDs by raw user-context key. Supply a set
                for each labeled query. The base loader ignores this argument. Defaults
                to ``None``.
        """
        super().__init__(config, dataset, sampler, shuffle=shuffle)


class LabledDataSortEvalDataLoader(FullSortEvalDataLoader):
    """Group warm positives by raw user-context key instead of RecBole user ID."""

    def __init__(self, config, dataset, sampler, shuffle=False, used_ids=None):
        """Prepare distinct positive items and same-context history for each eligible query.

        Args:
            config (CARSConfig): Resolved settings for the current dataset, model and
                task.
            dataset (Dataset): Dataset supplying the field schema and FIT vocabulary.
            sampler (Sampler or None): RecBole sampler, normally absent for labeled
                evaluation.
            shuffle (bool): Request shuffling. Labeled evaluation preserves query order.
                Defaults to ``False``.
            used_ids (Mapping or None): Item IDs by raw user-context key. Supply a set
                for each labeled query. The base loader ignores this argument. Defaults
                to ``None``.
        """
        self.config, self.dataset, self.sampler = config, dataset, sampler
        self.logger = getLogger()
        self.shuffle, self.is_sequential, self.pr = shuffle, False, 0
        self.batch_size = self.step = None
        self._init_batch_size_and_step()
        raw, inter = dataset.raw, dataset.inter_feat
        uid, iid, uc = dataset.uid_field, dataset.iid_field, dataset.ucid_field
        ctx = config["CONTEXT_SITUATION_FIELD"]
        label, rating = config["LABEL_FIELD"], config["RATING_FIELD"]
        positive = is_positive(raw[rating], config)
        queries, self.history, self.positives = [], [], []
        self.query_rows = queries
        self.skipped_rows, self.skip_reasons, self.skipped_types = [], [], []
        self.excluded_positives = self.skipped_queries = 0
        for key, indices in raw.groupby(uc, sort=False, observed=False, group_keys=True, dropna=True).indices.items():
            keep = positive[indices]
            cold = dataset.cold_item[indices]
            self.excluded_positives += int((keep & cold).sum())
            has_positive = keep.any()
            keep &= ~cold
            if not keep.any():
                self.skipped_rows.append(int(indices[0]))
                self.skip_reasons.append("cold_positives_only" if has_positive else "no_positive")
                self.skipped_types.append("old" if used_ids.get(key) else "new")
                self.skipped_queries += 1
                continue
            row = int(indices[0])
            # Spawn transfers a file descriptor for each CPU tensor. Keep
            # variable-length IDs as lists until the batch is materialised.
            self.history.append(sorted(used_ids[key]))
            self.positives.append(inter[iid][indices[keep]].unique().tolist())
            queries.append(row)
        self.has_positive_samples = bool(queries)
        features = {k: inter[k][queries] for k in inter.interaction if k not in (iid, rating, label)}
        # Evaluation-only IDs distinguish raw queries that share the unknown embedding.
        for name, field in [("_user", uid), ("_context", ctx), ("_query", uc)]:
            ids, _ = pd.factorize(raw[field].iloc[queries], sort=False)
            features[name] = torch.as_tensor(ids + 1, dtype=torch.long)
        self.uc_df = Interaction(features)

    @property
    def pr_end(self):
        """Count queries that have at least one warm positive.

        Returns:
            int: Exclusive upper bound for the batch cursor.
        """
        return len(self.positives)

    def _next_batch_data(self):
        """Return query features and sparse coordinates for history and positives."""
        sl = slice(self.pr, self.pr + self.step)
        self.pr += self.step

        def positions(groups):
            """Flatten per-query items into batch-local row and column tensors."""
            items = groups[sl]
            rows = [i for i, values in enumerate(items) for _ in values]
            ids = [item for values in items for item in values]
            return torch.tensor(rows, dtype=torch.long), torch.tensor(ids, dtype=torch.long)

        return self.uc_df[sl], positions(self.history), *positions(self.positives)
