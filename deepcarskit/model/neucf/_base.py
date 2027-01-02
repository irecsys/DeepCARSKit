"""Shared scoring rules for the neural factorization models."""
import torch

from deepcarskit.model.context_recommender import ContextRecommender


class _NeuralRecommender(ContextRecommender):
    """Cancel additive offsets shared by every candidate in a query."""

    def ranking_constant_parameters(self) -> dict[str, torch.Tensor]:
        """Zero the head intercept and optional user and context bias terms."""
        params = {"predict_layer.bias": self.predict_layer.bias * 0}
        if self.use_bias:
            params["user_bias.weight"] = self.user_bias.weight * 0
            for i, table in enumerate(self.context_bias):
                params[f"context_bias.{i}.weight"] = table.weight * 0
        return params
