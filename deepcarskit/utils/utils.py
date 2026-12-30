# @Time   : 2021/12
# @Author : Yong Zheng

"""Select activation modules, recommenders and trainer classes by name."""


import importlib
import torch.nn as nn

from recbole.utils.enum_type import ModelType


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


def get_model(model_name):
    """Locate a model class by its registered name.

    Args:
        model_name (str): Case-sensitive name of the recommender class.

    Returns:
        type: Recommender class ready for construction.

    Raises:
        ValueError: No module provides the requested model.
    """

    model_submodule_recbole = [
        'general_recommender',  'sequential_recommender', 'knowledge_aware_recommender',
         'exlib_recommender'
    ]

    model_submodule_deepcarskit = [
        'ae', 'fms', 'neucf'
    ]

    model_file_name = model_name.lower()
    model_module = None
    for submodule in model_submodule_deepcarskit:
        module_path = '.'.join(['deepcarskit.model', submodule, model_file_name])
        if importlib.util.find_spec(module_path, __name__):
            model_module = importlib.import_module(module_path, __name__)
            break

    if model_module is None:
        for submodule in model_submodule_recbole:
            module_path = '.'.join(['recbole.model', submodule, model_file_name])
            if importlib.util.find_spec(module_path, __name__):
                model_module = importlib.import_module(module_path, __name__)
                break

    if model_module is None:
        raise ValueError('`model_name` [{}] is not the name of an existing model.'.format(model_name))
    model_class = getattr(model_module, model_name)
    return model_class


def get_trainer(model_type, model_name):
    """Choose a dedicated trainer or the RecBole fallback for the model type.

    Args:
        model_type (ModelType): RecBole category used when no dedicated trainer exists.
        model_name (str): Case-sensitive name of the recommender class.

    Returns:
        type: Trainer class for the requested recommender.
    """
    try:
        return getattr(importlib.import_module('deepcarskit.trainer'), model_name + 'Trainer')
    except AttributeError:
        if model_type == ModelType.KNOWLEDGE:
            return getattr(importlib.import_module('recbole.trainer'), 'KGTrainer')
        elif model_type == ModelType.TRADITIONAL:
            return getattr(importlib.import_module('recbole.trainer'), 'TraditionalTrainer')
        else:
            return getattr(importlib.import_module('deepcarskit.trainer'), 'CARSTrainer')
