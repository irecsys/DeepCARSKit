"""Adapt RecBole search to exclude divergent trials from selection."""
from deepcarskit._vendor.recbole.trainer import HyperTuning

from deepcarskit.trainer.diagnostics import DivergedRun
from .quick_start import _recorded_trial


class CARSHyperTuning(HyperTuning):
    """Keep RecBole search while excluding candidates with divergent loss."""

    def __init__(self, **kwargs):
        """Supply the recorded objective to the RecBole search driver.

        Args:
            **kwargs (object): RecBole HyperTuning options other than objective_function.
        """
        super().__init__(objective_function=_recorded_trial, **kwargs)

    def trial(self, params):
        """Delegate scoring to RecBole and convert divergence to a failed Hyperopt trial.

        Args:
            params (dict): Hyperopt candidate settings for the experiment.

        Returns:
            dict: Search outcome with the failed run directory on divergence.
        """
        import hyperopt

        try:
            return super().trial(params)
        except DivergedRun as exc:
            # The record already exists. Returning before RecBole's comparison
            # also prevents a failed first candidate from becoming the best.
            return dict(status=hyperopt.STATUS_FAIL, run_dir=exc.summary["run_dir"])
