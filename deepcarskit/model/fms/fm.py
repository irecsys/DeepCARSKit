# -*- coding: utf-8 -*-
# @Time   : 2020/7/8 10:09
# @Author : Shanlei Mu
# @Email  : slmu@ruc.edu.cn
# @File   : fms.py

# UPDATE:
# @Time   : 2020/8/13,
# @Author : Zihan Lin
# @Email  : linzihan.super@foxmain.com

# UPDATE:
# @Time   : 2021/12
# @Author : Yong Zheng
# @Notes  : made changes to adapt it for CARS

"""Implement FM for context-aware recommendation.

References
----------
Steffen Rendle et al. "Factorization Machines." in ICDM 2010.

Notes
-----
Combine first-order weights and pairwise interactions over individual fields.
"""

import torch.nn as nn
from torch.nn.init import xavier_normal_

from deepcarskit.model.fms._base import _FMRecommender
from deepcarskit._vendor.recbole.model.layers import BaseFactorizationMachine


class FM(_FMRecommender):
    """Combine first-order weights and pairwise interactions over individual fields.

    By default topn_bce fits binary labels with BCE and sigmoid. With sampling,
    ranking losses use raw scores. Rating fits raw values with MSE.
    Shared settings include ``model``, ``device``, ``USER_ID_FIELD``, ``ITEM_ID_FIELD``,
    ``CONTEXT_SITUATION_FIELD``, ``LABEL_FIELD``, ``RATING_FIELD``, ``embedding_size``,
    ``ranking``, ``loss`` and ``out_activation`` resolved from ``output_preset``.

    The FM path uses ``double_tower`` set to false. It takes the user, item
    and atomic context fields, excluding composite keys and targets.

    Steffen Rendle et al. "Factorization Machines." in ICDM 2010.
    """

    def __init__(self, config, dataset):

        """Initialize the FM terms from the training field vocabulary.

        Args:
            config (CARSConfig): Resolved settings for the current dataset, model and
                task.
            dataset (Dataset): Dataset supplying the field schema and FIT vocabulary.
        """
        super(FM, self).__init__(config, dataset)

        # define layers and loss
        self.fm = BaseFactorizationMachine(reduce_sum=True)

        # parameters initialization
        self.apply(self._init_weights)
        self.token_embedding_table.zero_context_rows()
        self.first_order_linear.token_embedding_table.zero_context_rows()

    def _init_weights(self, module):
        """Initialize supported submodules and preserve reserved embedding rows."""
        if isinstance(module, nn.Embedding):
            xavier_normal_(module.weight.data)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()

    def forward(self, interaction):
        """Score each user-item pair with the supplied context and selected activation.

        Args:
            interaction (Interaction): Encoded rows on the model device.

        Returns:
            torch.Tensor: One score per example before any evaluation-time rating clipping.
        """
        fm_all_embeddings = self.concat_embed_input_fields(interaction)  # [batch_size, num_field, embed_dim]
        y = self.actfun(self.first_order_linear(interaction) + self.fm(fm_all_embeddings))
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
