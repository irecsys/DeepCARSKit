"""Neural matrix factorization using only user and item identifiers.

References
----------
He et al. (2017). Neural Collaborative Filtering. WWW 2017.

Notes
-----
Use the same evaluation queries and history masks as the contextual models.
"""
import torch
from torch import nn

from deepcarskit._vendor.recbole.model.layers import MLPLayers
from deepcarskit.model.neucf._base import _NeuralRecommender


class NeuMF(_NeuralRecommender):
    """Combine a generalized matrix factorization tower and an MLP with a linear head.

    Each FIT record supplies a user and item. Context remains available to the
    evaluator for grouping and history masking. Sampling always uses user scope.

    References
    ----------
    He et al. (2017). Neural Collaborative Filtering. WWW 2017.
    """

    def __init__(self, config, dataset):
        """Build the enabled branches and optional user and item biases.

        Args:
            config (CARSConfig): Resolved model, training and output settings.
            dataset (Dataset): FIT partition providing vocabulary sizes.
        """
        super().__init__(config, dataset)
        self.mf_train = config["mf_train"]
        self.mlp_train = config["mlp_train"]
        width = 0
        if self.mf_train:
            d = config["mf_embedding_size"]
            self.user_mf_embedding = nn.Embedding(self.n_users, d, padding_idx=0)
            self.item_mf_embedding = nn.Embedding(self.n_items, d, padding_idx=0)
            width += d
        if self.mlp_train:
            d = config["mlp_embedding_size"]
            self.user_mlp_embedding = nn.Embedding(self.n_users, d, padding_idx=0)
            self.item_mlp_embedding = nn.Embedding(self.n_items, d, padding_idx=0)
            self.mlp_layers = MLPLayers([2 * d, *config["mlp_hidden_size"]], config["dropout_prob"])
            self.mlp_layers.logger = None
            width += config["mlp_hidden_size"][-1]
        self.predict_layer = nn.Linear(width, 1)
        for table in self.modules():
            if isinstance(table, nn.Embedding):
                nn.init.normal_(table.weight, std=.01)
                with torch.no_grad():
                    table.weight[0].zero_()
        self._init_bias(dataset, atomic=None)

    def forward(self, user, item):
        """Combine enabled branches and apply the preset activation.

        Args:
            user (torch.Tensor): Encoded user IDs.
            item (torch.Tensor): Encoded item IDs.

        Returns:
            torch.Tensor: One score per input record.
        """
        towers = []
        if self.mf_train:
            towers.append(self.user_mf_embedding(user) * self.item_mf_embedding(item))
        if self.mlp_train:
            x = torch.cat((self.user_mlp_embedding(user), self.item_mlp_embedding(item)), dim=-1)
            towers.append(self.mlp_layers(x))
        return self._activate_score(self.predict_layer(torch.cat(towers, dim=-1)), user, item, None)

    def predict(self, interaction):
        """Score records independently of the context fields.

        Args:
            interaction (Interaction): Encoded records with user and item IDs.

        Returns:
            torch.Tensor: Activated scores in input order.
        """
        return self.forward(interaction[self.USER_ID], interaction[self.ITEM_ID])

    def calculate_loss(self, interaction):
        """Evaluate the configured ranking or regression objective.

        Args:
            interaction (Interaction): Labeled observations or candidate groups.

        Returns:
            torch.Tensor: The scalar mean loss.
        """
        if self._grouped:
            return self._ranking_loss(interaction)
        return self.loss(self.predict(interaction), interaction[self.LABEL])
