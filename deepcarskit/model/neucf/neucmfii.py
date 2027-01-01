# -*- coding: utf-8 -*-
# @Time   : 2022
# @Author : Yong Zheng



"""Implement NeuCMFii for context-aware recommendation.

References
----------
Yong Zheng, Gonzalo Florez Arias. "A Family of Neural Contextual Matrix Factorization Models for Context-Aware Recommendations", ACM UMAP, 2022

Notes
-----
Use mean-pooled condition embeddings in both the MF and MLP towers.
"""

import torch
import torch.nn as nn
from torch.nn.init import normal_

from deepcarskit.model.context_recommender import ContextRecommender
from deepcarskit.model.layers import ContextEmbedding
from deepcarskit._vendor.recbole.model.layers import MLPLayers
from deepcarskit._vendor.recbole.utils import InputType, EvaluatorType


class NeuCMFii(ContextRecommender):
    """Use mean-pooled condition embeddings in both the MF and MLP towers.

    The topn_bce preset fits binary labels with BCE and sigmoid. The rating
    preset fits raw ratings with MSE and a configurable output activation.
    Shared settings include ``model``, ``device``, ``USER_ID_FIELD``, ``ITEM_ID_FIELD``,
    ``CONTEXT_SITUATION_FIELD``, ``LABEL_FIELD``, ``RATING_FIELD``, ``embedding_size``,
    ``ranking``, ``loss`` and ``out_activation`` resolved from ``output_preset``.

    The active towers are selected by ``mf_train`` and ``mlp_train``. Their
    widths come from ``mf_embedding_size`` and ``mlp_embedding_size``. The MLP
    uses ``mlp_hidden_size`` and ``dropout_prob``. Enable ``use_bias`` to add user,
    item and context terms before activation. Legacy ``use_pretrain`` stays
    false. The legacy export helper reads ``mf_pretrain_path`` and
    ``mlp_pretrain_path``.

    Yong Zheng, Gonzalo Florez Arias. "A Family of Neural Contextual Matrix Factorization Models for Context-Aware Recommendations", ACM UMAP, 2022
    """

    input_type = InputType.POINTWISE

    def __init__(self, config, dataset):
        """Build the enabled towers and initialize context embeddings.

        Args:
            config (CARSConfig): Resolved settings for the current dataset, model and
                task.
            dataset (Dataset): Dataset supplying the field schema and FIT vocabulary.

        Raises:
            ValueError: Both MF and MLP are disabled.
        """
        super(NeuCMFii, self).__init__(config, dataset)

        # load parameters info
        self.mf_embedding_size = config['mf_embedding_size']
        self.mlp_embedding_size = config['mlp_embedding_size']
        self.mlp_hidden_size = config['mlp_hidden_size']
        self.dropout_prob = config['dropout_prob']
        self.mf_train = config['mf_train']
        self.mlp_train = config['mlp_train']
        self.use_pretrain = config['use_pretrain']
        self.mf_pretrain_path = config['mf_pretrain_path']
        self.mlp_pretrain_path = config['mlp_pretrain_path']

        # define layers and loss
        # Pooling design:
        # instead of concatenating one embedding per context dimension and inflating the final width,
        # we keep user/item embeddings at the original YAML sizes and fuse multiple context embeddings
        # by mean pooling in both MF and MLP branches.
        if not (self.mf_train or self.mlp_train):
            raise ValueError("Enable mf_train or mlp_train")
        num_mf_towers = 3
        if self.mf_train:
            self.user_mf_embedding = nn.Embedding(self.n_users, self.mf_embedding_size, padding_idx=0)
            self.item_mf_embedding = nn.Embedding(self.n_items, self.mf_embedding_size, padding_idx=0)
            self.context_situation_mf_embedding = nn.ModuleList(
                ContextEmbedding(n, self.mf_embedding_size) for n in self.n_contexts_conditions)
        if self.mlp_train:
            self.user_mlp_embedding = nn.Embedding(self.n_users, self.mlp_embedding_size, padding_idx=0)
            self.item_mlp_embedding = nn.Embedding(self.n_items, self.mlp_embedding_size, padding_idx=0)
            self.context_dimensions_mlp_embedding = nn.ModuleList(
                ContextEmbedding(n, self.mlp_embedding_size) for n in self.n_contexts_conditions)
            self.mlp_layers = MLPLayers([3 * self.mlp_embedding_size] + self.mlp_hidden_size, self.dropout_prob)
            self.mlp_layers.logger = None
        if self.mf_train and self.mlp_train:
            self.predict_layer = nn.Linear(num_mf_towers * self.mf_embedding_size + self.mlp_hidden_size[-1], 1)
        elif self.mf_train:
            self.predict_layer = nn.Linear(num_mf_towers * self.mf_embedding_size, 1)
        elif self.mlp_train:
            self.predict_layer = nn.Linear(self.mlp_hidden_size[-1], 1)

        # parameters initialization
        if self.use_pretrain:
            self.load_pretrain()
        else:
            self.apply(self._init_weights)
        self._init_bias(dataset, atomic=True)

    def _init_weights(self, module):
        """Initialize supported submodules and preserve reserved embedding rows."""
        if isinstance(module, nn.Embedding):
            normal_(module.weight.data, mean=0.0, std=0.01)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
            if isinstance(module, ContextEmbedding):
                module.weight.data[1].zero_()

    def forward(self, user, item, context_situation_list):
        """Score each user-item pair with the supplied context and selected activation.

        Args:
            user (torch.Tensor): One encoded user ID per row.
            item (torch.Tensor): One encoded item ID per row.
            context_situation_list (torch.Tensor): Atomic IDs of shape (dimensions,
                batch) in dataset order.

        Returns:
            torch.Tensor: One score per example before any evaluation-time rating clipping.
        """
        if self.mf_train:
            user_mf_e = self.user_mf_embedding(user)
            item_mf_e = self.item_mf_embedding(item)

            # Build one MF context embedding per context dimension, then fuse them by mean pooling.
            # This keeps the MF context representation in the same mf_embedding_size space as user/item.
            context_situation_mf_e = []
            for i in range(0, self.n_contexts_dim):
                condition = context_situation_list[i]
                context_situation_mf_e.append(self.context_situation_mf_embedding[i](condition))
            # Mean pooling avoids dimension explosion caused by concatenating all context dimensions.
            context_situation_mf_e = torch.stack(context_situation_mf_e, dim=1).mean(dim=1)
            mf_ui_output = torch.mul(user_mf_e, item_mf_e)  # [batch_size, embedding_size]
            mf_uc_output = torch.mul(user_mf_e, context_situation_mf_e)  # [batch_size, embedding_size]
            mf_ic_output = torch.mul(item_mf_e, context_situation_mf_e)  # [batch_size, embedding_size]
        if self.mlp_train:
            user_mlp_e = self.user_mlp_embedding(user)
            item_mlp_e = self.item_mlp_embedding(item)
            # Build one MLP context embedding per context dimension, then fuse them by mean pooling.
            # This produces a single pooled context vector with width mlp_embedding_size.
            context_situation_e = []
            for i in range(0, self.n_contexts_dim):
                condition = context_situation_list[i]
                context_situation_e.append(self.context_dimensions_mlp_embedding[i](condition))
            # Mean pooling keeps the MLP context branch aligned with the YAML-configured mlp_embedding_size.
            context_situation_e = torch.stack(context_situation_e, dim=1).mean(dim=1)
            mlp_output = self.mlp_layers(torch.cat((user_mlp_e, item_mlp_e, context_situation_e), -1))  # [batch_size, layers[-1]]

        if self.mf_train and self.mlp_train:
            output = self.predict_layer(torch.cat((mf_ui_output, mf_uc_output, mf_ic_output, mlp_output), -1))
        elif self.mf_train:
            output = self.predict_layer(torch.cat((mf_ui_output, mf_uc_output, mf_ic_output), -1))
        elif self.mlp_train:
            output = self.predict_layer(mlp_output)
        else:
            raise RuntimeError('mf_train and mlp_train can not be False at the same time')
        return self._activate_score(output, user, item, context_situation_list)

    def calculate_loss(self, interaction):
        """Evaluate the configured pointwise loss with the task-specific target.

        Args:
            interaction (Interaction): Encoded examples including binary labels for
                ranking or raw ratings for regression.

        Returns:
            torch.Tensor: Scalar mean BCE or MSE for the batch.
        """
        user = interaction[self.USER_ID]
        item = interaction[self.ITEM_ID]
        context_situation_list = self.getContextSituationList(interaction, self.CONTEXTS)
        label = interaction[self.LABEL]

        output = self.forward(user, item, context_situation_list)
        return self.loss(output, label)

    def predict(self, interaction):
        """Score interaction rows with their observed context for RecBole evaluation.

        Args:
            interaction (Interaction): Encoded rows on the model device.

        Returns:
            torch.Tensor: Activated pointwise scores in input order.
        """
        user = interaction[self.USER_ID]
        item = interaction[self.ITEM_ID]
        context_situation_list = self.getContextSituationList(interaction, self.CONTEXTS)
        return self.forward(user, item, context_situation_list)

    def dump_parameters(self):
        """Save a single active tower using its legacy pretraining path.

        Returns:
            None: Writes the model only when exactly one tower is enabled.
        """
        if self.mf_train and not self.mlp_train:
            save_path = self.mf_pretrain_path
            torch.save(self, save_path)
        elif self.mlp_train and not self.mf_train:
            save_path = self.mlp_pretrain_path
            torch.save(self, save_path)
