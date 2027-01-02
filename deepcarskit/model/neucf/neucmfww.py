# -*- coding: utf-8 -*-
# @Time   : 2022
# @Author : Yong Zheng



"""Implement NeuCMFww for context-aware recommendation.

References
----------
Yong Zheng, Gonzalo Florez Arias. "A Family of Neural Contextual Matrix Factorization Models for Context-Aware Recommendations", ACM UMAP, 2022

Notes
-----
Represent the whole situation separately in the MF and MLP towers.
"""

import torch
import torch.nn as nn
from torch.nn.init import normal_

from deepcarskit.model.neucf._base import _NeuralRecommender
from deepcarskit.model.layers import ContextEmbedding
from deepcarskit._vendor.recbole.model.layers import MLPLayers
from deepcarskit._vendor.recbole.utils import InputType, EvaluatorType


class NeuCMFww(_NeuralRecommender):
    """Represent the whole situation separately in the MF and MLP towers.

    By default topn_bce fits binary labels with BCE and sigmoid. With sampling,
    ranking losses use raw scores. Rating fits raw values with MSE.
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
        super(NeuCMFww, self).__init__(config, dataset)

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
        if not (self.mf_train or self.mlp_train):
            raise ValueError("Enable mf_train or mlp_train")
        if self.mf_train:
            self.user_mf_embedding = nn.Embedding(self.n_users, self.mf_embedding_size, padding_idx=0)
            self.item_mf_embedding = nn.Embedding(self.n_items, self.mf_embedding_size, padding_idx=0)
            self.context_situation_mf_embedding = ContextEmbedding(
                self.n_context_situation, self.mf_embedding_size)
        if self.mlp_train:
            self.user_mlp_embedding = nn.Embedding(self.n_users, self.mlp_embedding_size, padding_idx=0)
            self.item_mlp_embedding = nn.Embedding(self.n_items, self.mlp_embedding_size, padding_idx=0)
            self.context_situation_mlp_embedding = ContextEmbedding(
                self.n_context_situation, self.mlp_embedding_size)
            self.mlp_layers = MLPLayers([3 * self.mlp_embedding_size] + self.mlp_hidden_size, self.dropout_prob)
            self.mlp_layers.logger = None
        if self.mf_train and self.mlp_train:
            self.predict_layer = nn.Linear(3 * self.mf_embedding_size + self.mlp_hidden_size[-1], 1)
        elif self.mf_train:
            self.predict_layer = nn.Linear(3 * self.mf_embedding_size, 1)
        elif self.mlp_train:
            self.predict_layer = nn.Linear(self.mlp_hidden_size[-1], 1)

        # parameters initialization
        if self.use_pretrain:
            self.load_pretrain()
        else:
            self.apply(self._init_weights)
        self._init_bias(dataset, atomic=False)

    def _init_weights(self, module):
        """Initialize supported submodules and preserve reserved embedding rows."""
        if isinstance(module, nn.Embedding):
            normal_(module.weight.data, mean=0.0, std=0.01)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
            if isinstance(module, ContextEmbedding):
                module.weight.data[1].zero_()

    def forward(self, user, item, context_situation):
        """Score each user-item pair with the supplied context and selected activation.

        Args:
            user (torch.Tensor): One encoded user ID per row.
            item (torch.Tensor): One encoded item ID per row.
            context_situation (torch.Tensor): One encoded situation ID per row.

        Returns:
            torch.Tensor: One score per example before any evaluation-time rating clipping.
        """
        if self.mf_train:
            user_mf_e = self.user_mf_embedding(user)
            item_mf_e = self.item_mf_embedding(item)
            context_situation_mf_e = self.context_situation_mf_embedding(context_situation)
            mf_ui_output = torch.mul(user_mf_e, item_mf_e)  # [batch_size, embedding_size]
            mf_uc_output = torch.mul(user_mf_e, context_situation_mf_e)  # [batch_size, embedding_size]
            mf_ic_output = torch.mul(item_mf_e, context_situation_mf_e)  # [batch_size, embedding_size]
        if self.mlp_train:
            user_mlp_e = self.user_mlp_embedding(user)
            item_mlp_e = self.item_mlp_embedding(item)
            context_situation_mlp_e = self.context_situation_mlp_embedding(context_situation)
            mlp_output = self.mlp_layers(torch.cat((user_mlp_e, item_mlp_e, context_situation_mlp_e), -1))  # [batch_size, layers[-1]]

        if self.mf_train and self.mlp_train:
            output = self.predict_layer(torch.cat((mf_ui_output, mf_uc_output, mf_ic_output, mlp_output), -1))
        elif self.mf_train:
            output = self.predict_layer(torch.cat((mf_ui_output, mf_uc_output, mf_ic_output), -1))
        elif self.mlp_train:
            output = self.predict_layer(mlp_output)
        else:
            raise RuntimeError('mf_train and mlp_train can not be False at the same time')
        return self._activate_score(output, user, item, context_situation)

    def calculate_loss(self, interaction):
        """Evaluate the configured training objective on rows or candidate groups.

        Args:
            interaction (Interaction): Encoded examples including binary labels for
                ranking or raw ratings for regression.

        Returns:
            torch.Tensor: Scalar mean loss over rows, valid pairs or candidate groups.
        """
        if self._grouped:
            return self._ranking_loss(interaction)
        user = interaction[self.USER_ID]
        item = interaction[self.ITEM_ID]
        context_situation = interaction[self.CONTEXT_SITUATION_ID]
        label = interaction[self.LABEL]

        output = self.forward(user, item, context_situation)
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
        context_situation = interaction[self.CONTEXT_SITUATION_ID]
        return self.forward(user, item, context_situation)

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
