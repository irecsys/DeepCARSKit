
# @Time   : 2021/12
# @Author : Yong Zheng
# @Notes  : Inherit from recbole.model.layers.FMFirstOrderLinear



"""Define context-aware embedding lookups and the first-order FM term."""

from deepcarskit._vendor.recbole.model.layers import FMFirstOrderLinear


import numpy as np
import torch
import torch.nn as nn

from deepcarskit._vendor.recbole.utils import FeatureType


def fm_fields(dataset):
    """Select user, item and individual condition fields for both FM terms.

    Args:
        dataset (Dataset): Dataset supplying the field schema and FIT vocabulary.

    Returns:
        list: Ordered field names excluding targets and composite query identifiers.
    """
    return [dataset.uid_field, dataset.iid_field, *dataset.context_dims]

class ContextEmbedding(nn.Embedding):
    """Map PAD and UNK to one fixed zero vector."""

    def __init__(self, count, width):
        """Reserve index zero as the shared padding vector.

        Args:
            count (int): Vocabulary size including PAD and UNK, at least two.
            width (int): Positive embedding dimension.
        """
        super().__init__(count, width, padding_idx=0)

    def forward(self, indices):
        """Map unknown IDs to padding before the standard embedding lookup.

        Args:
            indices (torch.Tensor): Integer context IDs with 0 for PAD and 1 for UNK.

        Returns:
            torch.Tensor: Input shape with the embedding width appended.
        """
        return super().forward(indices.masked_fill(indices == 1, 0))


class FMEmbedding(nn.Module):
    """Store field-local token embeddings in one offset table."""

    def __init__(self, dims, offsets, width, context_columns):
        """Register offsets and context flags as device-aware buffers.

        Args:
            dims (sequence): Vocabulary sizes for each field including reserved rows.
            offsets (sequence): Starting row of each field in the combined embedding
                table.
            width (int): Positive embedding dimension.
            context_columns (sequence): Boolean flag for each atomic context field.
        """
        super().__init__()
        self.embedding = nn.Embedding(sum(dims), width, padding_idx=0)
        self.register_buffer("offsets", torch.as_tensor(offsets, dtype=torch.long), persistent=False)

        self.register_buffer("is_context", torch.tensor(context_columns, dtype=torch.bool), persistent=False)

    def zero_context_rows(self):
        """Reset the two reserved rows of each context field after initialization.

        Returns:
            None: Updates embedding weights without tracking gradients.
        """
        offsets = self.offsets[self.is_context]
        with torch.no_grad():
            self.embedding.weight[offsets] = 0
            self.embedding.weight[offsets + 1] = 0

    def forward(self, values):
        """Translate field IDs to offsets and mask reserved context values.

        Args:
            values (torch.Tensor): Local integer IDs of shape (batch, fields).

        Returns:
            torch.Tensor: Vectors of shape (batch, fields, width).
        """
        indices = values + self.offsets
        reserved = (values == 0) | ((values == 1) & self.is_context)
        return self.embedding(indices.masked_fill(reserved, 0))


class FMFirstOrderLinear(FMFirstOrderLinear):
    """Restrict the RecBole linear term to user, item and atomic context fields."""

    def __init__(self, config, dataset, output_dim=1):

        # The RecBole parent builds a second set including the rating column.
        """Construct the first-order tables with the same field order as the FM interaction term.

        Args:
            config (CARSConfig): Resolved settings for the current dataset, model and
                task.
            dataset (Dataset): Dataset supplying the field schema and FIT vocabulary.
            output_dim (int): Positive number of linear output channels. Defaults to
                ``1``.
        """
        nn.Module.__init__(self)
        self.field_names = fm_fields(dataset)
        if config['ranking']:
            self.LABEL = config['LABEL_FIELD']
        else:
            self.LABEL = config['RATING_FIELD']
        self.device = config['device']
        self.token_field_names = []
        self.token_field_dims = []
        self.float_field_names = []
        self.float_field_dims = []
        self.token_seq_field_names = []
        self.token_seq_field_dims = []
        for field_name in self.field_names:
            if field_name == config['RATING_FIELD'] or field_name == config['LABEL_FIELD']:
                continue
            if dataset.field2type[field_name] == FeatureType.TOKEN:
                self.token_field_names.append(field_name)
                self.token_field_dims.append(dataset.num(field_name))
            elif dataset.field2type[field_name] == FeatureType.TOKEN_SEQ:
                self.token_seq_field_names.append(field_name)
                self.token_seq_field_dims.append(dataset.num(field_name))
            else:
                self.float_field_names.append(field_name)
                self.float_field_dims.append(dataset.num(field_name))
        if len(self.token_field_dims) > 0:
            self.token_field_offsets = np.array((0, *np.cumsum(self.token_field_dims)[:-1]), dtype=int)
            self.token_embedding_table = FMEmbedding(
                self.token_field_dims, self.token_field_offsets, output_dim,
                [k in dataset.context_dims for k in self.token_field_names]
            )
        if len(self.float_field_dims) > 0:
            self.float_embedding_table = nn.Embedding(np.sum(self.float_field_dims, dtype=np.int32), output_dim)
        if len(self.token_seq_field_dims) > 0:
            self.token_seq_embedding_table = nn.ModuleList()
            for token_seq_field_dim in self.token_seq_field_dims:
                self.token_seq_embedding_table.append(nn.Embedding(token_seq_field_dim, output_dim))

        self.bias = nn.Parameter(torch.zeros((output_dim,)), requires_grad=True)

    def embed_float_fields(self, float_fields, embed=True):
        """Sum weighted numeric columns on the input device.

        Args:
            float_fields (torch.Tensor or None): Numeric columns of shape (batch,
                fields), if present.
            embed (bool): Apply learned feature weights when True or pass the input
                through when False. Defaults to ``True``.

        Returns:
            torch.Tensor or None: Linear contribution per example or unmodified input.
        """
        if not embed or float_fields is None:
            return float_fields
        indices = torch.arange(float_fields.shape[1], device=float_fields.device).expand_as(float_fields)
        weighted = self.float_embedding_table(indices) * float_fields.unsqueeze(2)
        return weighted.sum(dim=1, keepdim=True)
