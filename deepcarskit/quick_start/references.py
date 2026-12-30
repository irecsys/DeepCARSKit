"""Score FIT-only baselines through the same evaluation and export paths."""
import numpy as np
import torch

from deepcarskit.trainer.diagnostics import ValidationStats


class FixedPredictor(torch.nn.Module):
    """Use FIT popularity for topn_bce or the FIT mean rating for rating."""
    def __init__(self, fit):
        """Compute fixed values from ranking, RATING_FIELD and the configured threshold.

        Args:
            fit (Dataset): Training partition supplying the mean or positive-item counts.
        """
        super().__init__()
        # The common trainer allocates an optimizer. Reference runs never step it.
        self.anchor = torch.nn.Parameter(torch.zeros(()), requires_grad=False)
        if fit.config["ranking"]:
            counts = ValidationStats(fit).popularity
            self.register_buffer("scores", counts.float())
        else:
            key = fit.config["RATING_FIELD"]
            mean = fit.raw[key].to_numpy(dtype=np.float64).mean()
            self.register_buffer("scores", torch.tensor(mean, dtype=torch.float64))

    def predict(self, interaction):
        """Repeat the training mean for the supplied rating rows.

        Args:
            interaction (Interaction): Encoded rows on the model device.

        Returns:
            torch.Tensor: One prediction per interaction.
        """
        return self.scores.expand(len(interaction))

    def full_sort_predict(self, interaction):
        """Repeat training popularity over the item grid before masking.

        Args:
            interaction (Interaction): Encoded rows on the model device.

        Returns:
            torch.Tensor: Mutable query-by-item score matrix.
        """
        return self.scores.expand(len(interaction), -1).clone()


def evaluate_reference(trainer, valid):
    """Score the fixed predictor without optimizer updates or epoch selection.

    Args:
        trainer (CARSTrainer): Fold trainer configured with a fixed predictor.
        valid (DataLoader): Inner validation batches for the current fold.

    Returns:
        tuple: Selection score, validation metrics and None for the epoch.
    """
    trainer.current_epoch = None
    trainer.early_stopped = trainer.hit_epoch_limit = False
    trainer.updates_per_epoch = 0
    metrics = trainer.evaluate(valid, epoch=0)
    return metrics[trainer.valid_metric], metrics, None
