# @Time   : 2021/12
# @Author : Yong Zheng

"""Select activation modules, recommenders and trainer classes by name."""


import importlib
import torch.nn as nn


def build_activation(name: str) -> nn.Module:
    """Create the requested PyTorch output activation.

    Args:
        name (str): Activation name, one of leakyrelu, sigmoid, relu, tanh, gelu or
            identity. Presets further restrict the choice.

    Returns:
        torch.nn.Module: Newly constructed activation layer.

    Raises:
        ValueError: The name is missing or unknown.
    """
    if not isinstance(name, str):
        raise ValueError("out_activation must be explicit")
    key = name.strip().lower()
    mapping = {
        "leakyrelu": nn.LeakyReLU(),
        "sigmoid": nn.Sigmoid(),
        "relu": nn.ReLU(),
        "tanh": nn.Tanh(),
        "gelu": nn.GELU(),
        "identity": nn.Identity(),
    }
    if key not in mapping:
        raise ValueError(
            f"Unsupported out_activation='{name}'. "
            f"Choose from: {list(mapping.keys())}"
        )
    return mapping[key]


def _check_model_name(model_name):
    from deepcarskit.config.configurator import CARS_MODELS

    if model_name not in CARS_MODELS:
        raise ValueError(f"Unsupported model {model_name!r}. Choose from {', '.join(CARS_MODELS)}.")


def get_model(model_name):
    """Locate a DeepCARSKit model by its case-sensitive name.

    Args:
        model_name (str): Name of the local recommender class.

    Returns:
        type: Recommender class ready for construction.

    Raises:
        ValueError: The name is outside the supported DeepCARSKit models.
    """
    _check_model_name(model_name)
    family = "fms" if model_name in ("FM", "DeepFM") else "neucf"
    module = importlib.import_module(f"deepcarskit.model.{family}.{model_name.lower()}")
    return getattr(module, model_name)


def get_trainer(model_type, model_name):
    """Return the shared DeepCARSKit trainer for a supported model.

    Args:
        model_type (ModelType): Retained for compatibility with existing calls.
        model_name (str): Case-sensitive name of the local recommender class.

    Returns:
        type: The CARSTrainer class.

    Raises:
        ValueError: The name is outside the supported DeepCARSKit models.
    """
    _check_model_name(model_name)
    from deepcarskit.trainer import CARSTrainer

    return CARSTrainer
