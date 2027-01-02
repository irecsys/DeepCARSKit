"""Shared scoring rules for factorization machines."""
import torch

from deepcarskit.model.context_recommender import ContextRecommender


class _FMRecommender(ContextRecommender):
    """Keep only item-dependent linear terms in a ranking contrast."""

    def ranking_constant_parameters(self) -> dict[str, torch.Tensor]:
        """Mask the intercept and the non-item rows of the first-order table."""
        layer = self.first_order_linear
        item_index = 1
        if (len(layer.token_field_names) <= item_index
                or layer.token_field_names[item_index] != self.ITEM_ID):
            raise ValueError(f"Expected item field {self.ITEM_ID!r} at first-order field index {item_index}")
        start = layer.token_field_offsets[item_index]
        weight = layer.token_embedding_table.embedding.weight
        item = torch.zeros_like(weight)
        item[start:start + self.n_items] = 1
        return {"first_order_linear.token_embedding_table.embedding.weight": weight * item,
                "first_order_linear.bias": layer.bias * 0}
