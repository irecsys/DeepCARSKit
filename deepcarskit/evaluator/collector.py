# @Time   : 2026/02
# @Author : Yong Zheng
# @Notes  : Inherit from recbole.evaluator.Collector

"""Collect query identities and predictions on the scoring device."""

from deepcarskit._vendor.recbole.evaluator.register import Register
from deepcarskit._vendor.recbole.evaluator import Collector, DataStruct
import torch


class DeviceDataStruct(DataStruct):
    """Retain evaluation batches on the scoring device until metric extraction."""

    def update_tensor(self, name, value):
        """Append detached values without the RecBole transfer to CPU.

        Args:
            name (str): Collector key to create or append.
            value (torch.Tensor): New batch with records on axis zero.

        Returns:
            None: Updates the named tensor along the batch dimension.
        """
        part = value.detach()
        if name in self:
            self.set(name, torch.cat((self.get(name), part), dim=0))
        else:
            self.set(name, part.clone())


class CARSCollector(Collector):
    """Extend RecBole collection with per-situation query identities and masks."""

    def __init__(self, config):
        """Configure device-local storage and register task-specific output fields.

        Args:
            config (CARSConfig): Resolved settings for the current dataset, model and
                task.
        """
        self.config = config
        self.data_struct = DeviceDataStruct()
        self.register = Register(config)
        self.full = ('full' in config['eval_args']['mode'])
        self.topk = self.config['topk']
        self.device = self.config['device']

        if self.config['save_per_uc_metrics']:
            extra_fields = ['data.uid', 'data.cid', 'data.ucid']
            # rec.topk is only meaningful for ranking tasks; skipping it for rating prediction
            # avoids 2D indexing errors when scores_tensor is 1D (VALUE evaluation)
            if self.config['ranking']:
                extra_fields = ['rec.topk'] + extra_fields
            for f in extra_fields:
                setattr(self.register, f, True)

    def clear(self):
        """Discard observations between evaluation stages.

        Returns:
            None: Empties the current data structure.
        """
        self.data_struct._data_dict.clear()

    def eval_batch_collect(
        self, scores_tensor: torch.Tensor, interaction, positive_u: torch.Tensor, positive_i: torch.Tensor
    ):
        """Extend RecBole collection with context keys and deterministic ranked hits.

        Args:
            scores_tensor (torch.Tensor): Flat predictions or a score matrix with one row
                per query.
            interaction (Interaction): Encoded rows on the model device.
            positive_u (torch.Tensor or None): Batch-local positive row indices when
                ranking.
            positive_i (torch.Tensor or None): Positive item IDs aligned with positive_u
                when ranking.

        Returns:
            None: Accumulates the requested resources on the evaluation device.
        """
        uid = interaction[self.config['USER_ID_FIELD']].to(self.device)
        cid = interaction[self.config['CONTEXT_SITUATION_FIELD']].to(self.device)
        ucid = interaction[self.config['USER_CONTEXT_FIELD']].to(self.device)

        if "_query" in interaction:
            uid, cid, ucid = (interaction[k].to(self.device) for k in ("_user", "_context", "_query"))
        self.data_struct.update_tensor('data.uid', uid)
        self.data_struct.update_tensor('data.cid', cid)
        self.data_struct.update_tensor('data.ucid', ucid)

        if self.register.need("rec.items") or self.register.need("rec.topk"):
            # Stable descending order retains ascending item IDs on ties.
            topk_idx = scores_tensor.argsort(dim=-1, descending=True, stable=True)[:, :max(self.topk)]
        if self.register.need("rec.items"):
            self.data_struct.update_tensor("rec.items", topk_idx)
        if self.register.need("rec.topk"):
            pos_matrix = torch.zeros_like(scores_tensor, dtype=torch.int)
            pos_matrix.index_put_((positive_u, positive_i), pos_matrix.new_ones(()))
            pos_matrix.masked_fill_(~torch.isfinite(scores_tensor), 0)
            pos_len_list = pos_matrix.sum(dim=1, keepdim=True)
            pos_idx = torch.gather(pos_matrix, dim=1, index=topk_idx)
            missing = max(self.topk) - pos_idx.shape[1]
            pos_idx = torch.nn.functional.pad(pos_idx, (0, missing), value=0)
            result = torch.cat((pos_idx, pos_len_list), dim=1)
            self.data_struct.update_tensor('rec.topk', result)

        if self.register.need('rec.meanrank'):

            desc_scores, desc_index = torch.sort(scores_tensor, dim=-1, descending=True, stable=True)

            # get the index of positive items in the ranking list
            pos_matrix = torch.zeros_like(scores_tensor)
            pos_matrix.index_put_((positive_u, positive_i), pos_matrix.new_ones(()))
            pos_index = torch.gather(pos_matrix, dim=1, index=desc_index)

            avg_rank = self._average_rank(desc_scores)
            pos_rank_sum = torch.where(pos_index == 1, avg_rank, torch.zeros_like(avg_rank)).sum(dim=-1, keepdim=True)

            pos_matrix.masked_fill_(~torch.isfinite(scores_tensor), 0)
            pos_len_list = pos_matrix.sum(dim=1, keepdim=True)
            user_len_list = desc_scores.argmin(dim=1, keepdim=True)
            result = torch.cat((pos_rank_sum, user_len_list, pos_len_list), dim=1)
            self.data_struct.update_tensor('rec.meanrank', result)

        if self.register.need('rec.score'):
            self.data_struct.update_tensor('rec.score', scores_tensor)

        if self.register.need('data.label'):
            self.label_field = self.config['LABEL_FIELD']
            if self.config['ranking']:
                self.data_struct.update_tensor('data.label', interaction[self.label_field].to(self.device))
            else:
                self.data_struct.update_tensor('data.label', interaction[self.config['RATING_FIELD']].to(self.device))
