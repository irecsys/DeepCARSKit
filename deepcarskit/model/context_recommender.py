# @Time   : 2021/12
# @Author : Yong Zheng

"""Define the common target, embedding and scoring operations for CARS models."""

import numpy as np
import torch
import torch.nn as nn

from deepcarskit._vendor.recbole.model.abstract_recommender import AbstractRecommender
from deepcarskit.model._ranking import _candidate_loss
from deepcarskit.model.layers import ContextEmbedding, FMEmbedding, fm_fields
from deepcarskit._vendor.recbole.utils import ModelType, InputType, FeatureSource, FeatureType, set_color, EvaluatorType
from deepcarskit.model.layers import FMFirstOrderLinear
from deepcarskit.utils import build_activation


class _Scores(nn.Module):
    """Adapt model-specific forward signatures to one Interaction interface."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, batch):
        return self.model.predict(batch)


class ContextRecommender(AbstractRecommender):
    """Connect RecBole interactions to FIT vocabularies and explicit task targets.

    By default topn_bce fits binary labels with BCE and sigmoid. With sampling,
    ranking losses use raw scores. Rating fits raw values with MSE.
    Shared settings include ``model``, ``device``, ``USER_ID_FIELD``, ``ITEM_ID_FIELD``,
    ``CONTEXT_SITUATION_FIELD``, ``LABEL_FIELD``, ``RATING_FIELD``, ``embedding_size``,
    ``ranking``, ``loss`` and ``out_activation`` resolved from ``output_preset``.
    """
    type = ModelType.CONTEXT
    input_type = InputType.POINTWISE

    def __init__(self, config, dataset):
        """Select the rating or label field and allocate FM tables only for FM models.

        Args:
            config (CARSConfig): Resolved settings for the current dataset, model and
                task.
            dataset (Dataset): Dataset supplying the field schema and FIT vocabulary.
        """
        super(ContextRecommender, self).__init__()
        self.config = config

        self.field_names = fm_fields(dataset)

        self.USER_ID = config['USER_ID_FIELD']
        self.ITEM_ID = config['ITEM_ID_FIELD']
        self.CONTEXT_SITUATION_ID = config['CONTEXT_SITUATION_FIELD']

        self.LABEL = config["LABEL_FIELD"] if config["ranking"] else config["RATING_FIELD"]
        self._grouped = config["loss"] in ("bpr", "softmax")
        if not self._grouped:
            self.loss = {"bce": nn.BCELoss, "mse": nn.MSELoss,
                         "bce_logits": nn.BCEWithLogitsLoss}[config["loss"]]()
        self.actfun = build_activation(config["out_activation"])

        # Use exactly the atomic token fields validated by the data loader.
        self.CONTEXTS = list(dataset.context_dims)
        self.n_context_situation = dataset.num(self.CONTEXT_SITUATION_ID)

        msghead = "Loaded context variables: "
        if self.n_context_situation == 0:
            msg = ' '.join(self.CONTEXTS) + ', without context situation ID: ' + self.CONTEXT_SITUATION_ID
        else:
            msg = ' '.join(self.CONTEXTS) + ', with context situation ID: ' + self.CONTEXT_SITUATION_ID
        self.logger.info(set_color(msghead, 'yellow') + msg)

        self.n_users = dataset.num(self.USER_ID)
        self.n_items = dataset.num(self.ITEM_ID)
        # number of context variables
        self.n_contexts_dim = len(self.CONTEXTS)
        # number of context conditions in each dimension
        self.n_contexts_conditions = []

        for i in range(self.n_contexts_dim):
            dim=self.CONTEXTS[i]
            n_dim = dataset.num(dim)
            self.n_contexts_conditions.append(n_dim)

        self.embedding_size = config['embedding_size']
        self.device = config['device']
        if config["model"] not in ("FM", "DeepFM"):
            return
        self.double_tower = config['double_tower']
        self.token_field_names = []
        self.token_field_dims = []
        self.float_field_names = []
        self.float_field_dims = []
        self.token_seq_field_names = []
        self.token_seq_field_dims = []
        self.num_feature_field = 0

        if self.double_tower:
            self.user_field_names = dataset.fields(source=[FeatureSource.USER, FeatureSource.USER_ID])
            self.item_field_names = dataset.fields(source=[FeatureSource.ITEM, FeatureSource.ITEM_ID])
            self.field_names = self.user_field_names + self.item_field_names
            self.user_token_field_num = 0
            self.user_float_field_num = 0
            self.user_token_seq_field_num = 0
            for field_name in self.user_field_names:
                if dataset.field2type[field_name] == FeatureType.TOKEN:
                    self.user_token_field_num += 1
                elif dataset.field2type[field_name] == FeatureType.TOKEN_SEQ:
                    self.user_token_seq_field_num += 1
                else:
                    self.user_float_field_num += dataset.num(field_name)
            self.item_token_field_num = 0
            self.item_float_field_num = 0
            self.item_token_seq_field_num = 0
            for field_name in self.item_field_names:
                if dataset.field2type[field_name] == FeatureType.TOKEN:
                    self.item_token_field_num += 1
                elif dataset.field2type[field_name] == FeatureType.TOKEN_SEQ:
                    self.item_token_seq_field_num += 1
                else:
                    self.item_float_field_num += dataset.num(field_name)

        for field_name in self.field_names:
            if field_name == self.config['RATING_FIELD'] or field_name == self.config['LABEL_FIELD']:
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
            self.num_feature_field += 1
        if len(self.token_field_dims) > 0:
            self.token_field_offsets = np.array((0, *np.cumsum(self.token_field_dims)[:-1]), dtype=int)
            self.token_embedding_table = FMEmbedding(
                self.token_field_dims, self.token_field_offsets, self.embedding_size,
                [k in self.CONTEXTS for k in self.token_field_names]
            )
        if len(self.float_field_dims) > 0:
            self.float_embedding_table = nn.Embedding(
                np.sum(self.float_field_dims, dtype=np.int32), self.embedding_size
            )
        if len(self.token_seq_field_dims) > 0:
            self.token_seq_embedding_table = nn.ModuleList()
            for token_seq_field_dim in self.token_seq_field_dims:
                self.token_seq_embedding_table.append(nn.Embedding(token_seq_field_dim, self.embedding_size))

        self.first_order_linear = FMFirstOrderLinear(config, dataset)

    def ranking_constant_parameters(self) -> dict[str, torch.Tensor]:
        """Declare within-query constants to cancel during BPR and softmax training.

        Returns:
            dict[str, torch.Tensor]: Model-relative parameter names mapped to
            differentiable replacements for candidate scoring. The default leaves
            all parameters intact. Use a zero multiplier for a shared offset.
        """
        return {}

    def _ranking_loss(self, interaction):
        """Use the shared candidate scorer for BPR and both softmax modes."""
        return _candidate_loss(_Scores(self), interaction, item_field=self.ITEM_ID,
                               loss=self.config["loss"], limit=self.config["eval_batch_size"])

    def embed_float_fields(self, float_fields, embed=True):
        """Scale numeric feature embeddings by their input values.

        Args:
            float_fields (torch.Tensor or None): Numeric columns of shape (batch,
                fields), if present.
            embed (bool): Apply learned feature weights when True or pass the input
                through when False. Defaults to ``True``.

        Returns:
            torch.Tensor or None: Weighted columns or the unchanged input.
        """
        # input Tensor shape : [batch_size, num_float_field]
        if not embed or float_fields is None:
            return float_fields

        num_float_field = float_fields.shape[1]
        # [batch_size, num_float_field]
        index = torch.arange(num_float_field, device=float_fields.device).expand_as(float_fields)

        # [batch_size, num_float_field, embed_dim]
        float_embedding = self.float_embedding_table(index)
        float_embedding = torch.mul(float_embedding, float_fields.unsqueeze(2))

        return float_embedding

    def _mlp_input_width(self, default):
        """Resolve atomic pooling and count the user, item and context input widths."""
        mode = self.config["mlp_context_pooling"]
        self._mean_context = (default if mode == "auto" else mode) == "mean"
        return (2 + (1 if self._mean_context else self.n_contexts_dim)) * self.mlp_embedding_size

    def _mlp_context(self, conditions):
        """Pool independent condition embeddings in dataset order for the MLP."""
        parts = [table(conditions[i]) for i, table in enumerate(self.context_dimensions_mlp_embedding)]
        if self._mean_context:
            return torch.stack(parts, dim=1).mean(dim=1)
        return torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]

    def _init_bias(self, fit, atomic):
        """Allocate zero-initialized entity and context biases when enabled."""
        self.use_bias = self.config["use_bias"]
        if not self.use_bias:
            return
        self.atomic_bias = atomic
        self.user_bias = ContextEmbedding(self.n_users, 1)
        self.item_bias = ContextEmbedding(self.n_items, 1)
        sizes = self.n_contexts_conditions if atomic else [self.n_context_situation]
        if atomic is None:  # Context-free NeuMF has only user and item biases.
            sizes = []
        self.context_bias = nn.ModuleList(ContextEmbedding(n, 1) for n in sizes)
        for table in (self.user_bias, self.item_bias, *self.context_bias):
            nn.init.zeros_(table.weight)
        if not self.config["ranking"]:
            nn.init.constant_(self.predict_layer.bias, float(fit.raw[self.config["RATING_FIELD"]].mean()))

    def _activate_score(self, score, user, item, context):
        """Add any requested biases before applying the task activation."""
        if self.use_bias:
            score = score + self.user_bias(user) + self.item_bias(item)
            conditions = context if self.atomic_bias else (context,)
            for index, table in enumerate(self.context_bias):
                score = score + table(conditions[index])
        return self.actfun(score).squeeze(-1)

    def getContextSituationList(self, interaction, context_dims):
        """Stack condition IDs in model order on the configured device.

        Args:
            interaction (Interaction): Encoded rows on the model device.
            context_dims (sequence): Atomic field names in model order.

        Returns:
            torch.Tensor: IDs with dimensions first and examples second.
        """
        return torch.stack([interaction[dim] for dim in context_dims], dim=0).to(self.device)

    def getContextSituationDict(self, interaction, context_dims):
        """Index the input tensors by atomic context name.

        Args:
            interaction (Interaction): Encoded rows on the model device.
            context_dims (sequence): Atomic field names in model order.

        Returns:
            dict: A tensor for each supplied field name.
        """
        situation = {}
        for dim in context_dims:
            situation[dim] = interaction[dim]
        return situation

    def embed_token_fields(self, token_fields):
        """Look up embeddings in the joint token table.

        Args:
            token_fields (torch.Tensor or None): Integer IDs of shape (batch, fields).

        Returns:
            torch.Tensor or None: Batch by field by embedding, or None for missing input.
        """
        # input Tensor shape : [batch_size, num_token_field]
        if token_fields is None:
            return None
        # [batch_size, num_token_field, embed_dim]
        token_embedding = self.token_embedding_table(token_fields)

        return token_embedding

    def embed_token_seq_fields(self, token_seq_fields, mode='mean'):
        """Reduce padded sequences to one embedding per field.

        Args:
            token_seq_fields (list): Per-field matrices of padded token IDs, one row per
                example.
            mode (str): Pool non-padding embeddings by mean, max or sum. Defaults to
                ``'mean'``.

        Returns:
            torch.Tensor or None: Pooled vectors along the field axis, if present.
        """
        # input is a list of Tensor shape of [batch_size, seq_len]
        fields_result = []
        for i, token_seq_field in enumerate(token_seq_fields):
            embedding_table = self.token_seq_embedding_table[i]
            mask = token_seq_field != 0  # [batch_size, seq_len]
            mask = mask.float()
            value_cnt = torch.sum(mask, dim=1, keepdim=True)  # [batch_size, 1]

            token_seq_embedding = embedding_table(token_seq_field)  # [batch_size, seq_len, embed_dim]

            mask = mask.unsqueeze(2).expand_as(token_seq_embedding)  # [batch_size, seq_len, embed_dim]
            if mode == 'max':
                masked_token_seq_embedding = token_seq_embedding - (1 - mask) * 1e9  # [batch_size, seq_len, embed_dim]
                result = torch.max(masked_token_seq_embedding, dim=1, keepdim=True)  # [batch_size, 1, embed_dim]
            elif mode == 'sum':
                masked_token_seq_embedding = token_seq_embedding * mask.float()
                result = torch.sum(masked_token_seq_embedding, dim=1, keepdim=True)  # [batch_size, 1, embed_dim]
            else:
                masked_token_seq_embedding = token_seq_embedding * mask.float()
                result = torch.sum(masked_token_seq_embedding, dim=1)  # [batch_size, embed_dim]
                eps = torch.FloatTensor([1e-8]).to(self.device)
                result = torch.div(result, value_cnt + eps)  # [batch_size, embed_dim]
                result = result.unsqueeze(1)  # [batch_size, 1, embed_dim]
            fields_result.append(result)
        if len(fields_result) == 0:
            return None
        else:
            return torch.cat(fields_result, dim=1)  # [batch_size, num_token_seq_field, embed_dim]

    def double_tower_embed_input_fields(self, interaction):
        """Split embedded features between the user and item towers.

        Args:
            interaction (Interaction): Encoded rows on the model device.

        Returns:
            tuple: Sparse and dense user embeddings followed by the corresponding item
                embeddings.
        """
        if not self.double_tower:
            raise RuntimeError('Please check your model hyper parameters and set \'double tower\' as True')
        sparse_embedding, dense_embedding = self.embed_input_fields(interaction)
        if dense_embedding is not None:
            first_dense_embedding, second_dense_embedding = \
                torch.split(dense_embedding, [self.user_float_field_num, self.item_float_field_num], dim=1)
        else:
            first_dense_embedding, second_dense_embedding = None, None

        if sparse_embedding is not None:
            sizes = [
                self.user_token_seq_field_num, self.item_token_seq_field_num, self.user_token_field_num,
                self.item_token_field_num
            ]
            first_token_seq_embedding, second_token_seq_embedding, first_token_embedding, second_token_embedding = \
                torch.split(sparse_embedding, sizes, dim=1)
            first_sparse_embedding = torch.cat([first_token_seq_embedding, first_token_embedding], dim=1)
            second_sparse_embedding = torch.cat([second_token_seq_embedding, second_token_embedding], dim=1)
        else:
            first_sparse_embedding, second_sparse_embedding = None, None

        return first_sparse_embedding, first_dense_embedding, second_sparse_embedding, second_dense_embedding

    def concat_embed_input_fields(self, interaction):
        """Combine sparse and dense embeddings along the field axis.

        Args:
            interaction (Interaction): Encoded rows on the model device.

        Returns:
            torch.Tensor: Feature vectors grouped by example.
        """
        sparse_embedding, dense_embedding = self.embed_input_fields(interaction)
        all_embeddings = []
        if sparse_embedding is not None:
            all_embeddings.append(sparse_embedding)
        if dense_embedding is not None and len(dense_embedding.shape) == 3:
            all_embeddings.append(dense_embedding)
        return torch.cat(all_embeddings, dim=1)  # [batch_size, num_field, embed_dim]

    def embed_input_fields(self, interaction):
        """Gather field embeddings from the current interaction.

        Args:
            interaction (Interaction): Encoded rows on the model device.

        Returns:
            tuple: Sparse and dense embedding tensors, with None for an absent group.
        """
        float_fields = []
        for field_name in self.float_field_names:
            if len(interaction[field_name].shape) == 2:
                float_fields.append(interaction[field_name])
            else:
                float_fields.append(interaction[field_name].unsqueeze(1))
        if len(float_fields) > 0:
            float_fields = torch.cat(float_fields, dim=1)  # [batch_size, num_float_field]
        else:
            float_fields = None
        # [batch_size, num_float_field] or [batch_size, num_float_field, embed_dim] or None
        float_fields_embedding = self.embed_float_fields(float_fields)

        token_fields = []
        for field_name in self.token_field_names:
            token_fields.append(interaction[field_name].unsqueeze(1))
        if len(token_fields) > 0:
            token_fields = torch.cat(token_fields, dim=1)  # [batch_size, num_token_field]
        else:
            token_fields = None
        # [batch_size, num_token_field, embed_dim] or None
        token_fields_embedding = self.embed_token_fields(token_fields)

        token_seq_fields = []
        for field_name in self.token_seq_field_names:
            token_seq_fields.append(interaction[field_name])
        # [batch_size, num_token_seq_field, embed_dim] or None
        token_seq_fields_embedding = self.embed_token_seq_fields(token_seq_fields)

        if token_fields_embedding is None:
            sparse_embedding = token_seq_fields_embedding
        else:
            if token_seq_fields_embedding is None:
                sparse_embedding = token_fields_embedding
            else:
                sparse_embedding = torch.cat([token_fields_embedding, token_seq_fields_embedding], dim=1)

        dense_embedding = float_fields_embedding

        # sparse_embedding shape: [batch_size, num_token_seq_field+num_token_field, embed_dim] or None
        # dense_embedding shape: [batch_size, num_float_field] or [batch_size, num_float_field, embed_dim] or None
        return sparse_embedding, dense_embedding
