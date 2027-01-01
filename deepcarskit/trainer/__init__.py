"""Expose the context-aware trainer alongside RecBole trainers."""

from deepcarskit.trainer.trainer import CARSTrainer
from deepcarskit._vendor.recbole.trainer import *

__all__ = ['Trainer', 'KGTrainer', 'KGATTrainer', 'S3RecTrainer', 'CARSTrainer']
