# -*- coding: utf-8 -*-
# @Time   : 2020/7/8
# @Author : Shanlei Mu
# @Email  : slmu@ruc.edu.cn
# @File   : deepfm.py

# UPDATE:
# @Time   : 2020/8/14
# @Author : Zihan Lin
# @Email  : linzihan.super@foxmain.com

# UPDATE:
# @Time   : 2021/12
# @Author : Yong Zheng
# @Notes  : made changes to adapt it for CARS

"""Implement DeepFM for context-aware recommendation.

References
----------
Huifeng Guo et al. "DeepFM: A Factorization-Machine based Neural Network for CTR Prediction." in IJCAI 2017.

Notes
-----
Share field embeddings between the factorization machine and an MLP.
"""

import torch.nn as nn
from torch.nn.init import xavier_normal_, constant_

from deepcarskit.model.fms._base import _FMRecommender
from deepcarskit._vendor.recbole.model.layers import BaseFactorizationMachine, MLPLayers
from deepcarskit._vendor.recbole.utils import EvaluatorType


class DeepFM(_FMRecommender):
    """Share field embeddings between the factorization machine and an MLP.

    By default topn_bce fits binary labels with BCE and sigmoid. With sampling,
    ranking losses use raw scores. Rating fits raw values with MSE.
    Shared settings include ``model``, ``device``, ``USER_ID_FIELD``, ``ITEM_ID_FIELD``,
    ``CONTEXT_SITUATION_FIELD``, ``LABEL_FIELD``, ``RATING_FIELD``, ``embedding_size``,
    ``ranking``, ``loss`` and ``out_activation`` resolved from ``output_preset``.

    The FM path uses ``double_tower`` set to false. It takes the user, item
    and atomic context fields, excluding composite keys and targets.
    The MLP uses ``mlp_hidden_size`` and ``dropout_prob``.

    Huifeng Guo et al. "DeepFM: A Factorization-Machine based Neural Network for CTR Prediction." in IJCAI 2017.
    """

    def __init__(self, config, dataset):
        """Initialize the FM terms from the training field vocabulary.

        Args:
            config (CARSConfig): Resolved settings for the current dataset, model and
                task.
            dataset (Dataset): Dataset supplying the field schema and FIT vocabulary.
        """
        super(DeepFM, self).__init__(config, dataset)

        # load parameters info
        self.config = config
        self.mlp_hidden_size = config['mlp_hidden_size']
        self.dropout_prob = config['dropout_prob']

        # define layers and loss
        self.fm = BaseFactorizationMachine(reduce_sum=True)
        size_list = [self.embedding_size * self.num_feature_field] + self.mlp_hidden_size
        self.mlp_layers = MLPLayers(size_list, self.dropout_prob)
        self.deep_predict_layer = nn.Linear(self.mlp_hidden_size[-1], 1)  # Linear product to the final score

        # parameters initialization
        self.apply(self._init_weights)
        self.token_embedding_table.zero_context_rows()
        self.first_order_linear.token_embedding_table.zero_context_rows()

    def ranking_constant_parameters(self):
        """Cancel the deep intercept as well as the shared FM offsets."""
        params = super().ranking_constant_parameters()
        params["deep_predict_layer.bias"] = self.deep_predict_layer.bias * 0
        return params

    def _init_weights(self, module):
        """Initialize supported submodules and preserve reserved embedding rows."""
        if isinstance(module, nn.Embedding):
            xavier_normal_(module.weight.data)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, nn.Linear):
            xavier_normal_(module.weight.data)
            if module.bias is not None:
                constant_(module.bias.data, 0)

    def forward(self, interaction):
        """Score each user-item pair with the supplied context and selected activation.

        Args:
            interaction (Interaction): Encoded rows on the model device.

        Returns:
            torch.Tensor: One score per example before any evaluation-time rating clipping.
        """
        deepfm_all_embeddings = self.concat_embed_input_fields(interaction)  # [batch_size, num_field, embed_dim]
        batch_size = deepfm_all_embeddings.shape[0]
        y_fm = self.first_order_linear(interaction) + self.fm(deepfm_all_embeddings)

        y_deep = self.deep_predict_layer(self.mlp_layers(deepfm_all_embeddings.view(batch_size, -1)))
        y = self.actfun(y_fm + y_deep)
        return y.squeeze(-1)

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
        label = interaction[self.LABEL]
        output = self.forward(interaction)
        return self.loss(output, label)

    def predict(self, interaction):
        """Score interaction rows with their observed context for RecBole evaluation.

        Args:
            interaction (Interaction): Encoded rows on the model device.

        Returns:
            torch.Tensor: Activated pointwise scores in input order.
        """
        return self.forward(interaction)
