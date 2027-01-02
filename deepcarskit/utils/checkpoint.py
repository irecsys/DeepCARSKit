"""Serialize fold checkpoints and load them with explicit device placement."""
import platform

from deepcarskit._vendor import recbole
import torch

import deepcarskit


def _numbers(value, *, decode=False):
    # Torch 1.13's weights-only unpickler cannot read pickle BINFLOAT (opcode 71).
    """Convert special floating-point values to or from portable container entries."""
    if isinstance(value, dict):
        if decode and value.keys() == {"__dck_float__"}:
            return float.fromhex(value["__dck_float__"])
        return {k: _numbers(v, decode=decode) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(_numbers(v, decode=decode) for v in value)
    if isinstance(value, float) and not decode:
        return {"__dck_float__": value.hex()}
    return value


def save_checkpoint(path, trainer, epoch):
    """Write model and optimizer state with plain configuration data.

    Args:
        path (str or Path): Destination file.
        trainer (CARSTrainer): Owner of the current fold, model, optimizer and selection
            state.
        epoch (int): Zero-based epoch stored with the weights.

    Returns:
        None: Saves the current fold state.
    """
    from deepcarskit.quick_start.outputs import plain

    config = trainer.config
    state = dict(state_dict=trainer.model.state_dict(), config=plain(config.final_config_dict),
                 options=plain(config.external_config_dict), fold=config["current_fold"],
                 model=config["model"], epoch=epoch, best_epoch=epoch, optimizer=trainer.optimizer.state_dict(),
                 best_valid_score=float(trainer.best_valid_score),
                 best_valid_result=plain(trainer.best_valid_result),
                 versions=dict(python=platform.python_version(), torch=str(torch.__version__),
                               recbole=recbole.__version__, deepcarskit=deepcarskit.__version__))
    for key in ("config", "options", "optimizer", "best_valid_score", "best_valid_result"):
        state[key] = _numbers(state[key])
    if hasattr(trainer, "_sampling_resume"):
        state["sampling_resume"] = _numbers(trainer._sampling_resume)
        state["best_epoch"] = trainer.best_epoch
    torch.save(state, path)


def load_checkpoint(path, *, map_location):
    """Load a v3 checkpoint using explicit placement and restricted loading.

    Args:
        path (str or Path): Compatible DeepCARSKit checkpoint to read.
        map_location (str or torch.device): Explicit target such as cpu or cuda:0.

    Returns:
        dict: Checked checkpoint with decoded configuration values.

    Raises:
        ValueError: Device placement is missing or the checkpoint format is invalid.
    """
    if map_location is None:
        raise ValueError("Explicit map_location required")
    obj = torch.load(path, map_location=map_location, weights_only=True)
    required = {"config", "state_dict", "model", "fold", "versions", "options"}
    if (not isinstance(obj, dict) or not required.issubset(obj)
            or type(obj["config"]) is not dict or obj["model"] != obj["config"]["model"]
            or obj["fold"] != obj["config"].get("current_fold", 0)):
        raise ValueError(f"Invalid v3 checkpoint: {path}")
    for key in ("config", "options", "optimizer", "best_valid_score", "best_valid_result"):
        obj[key] = _numbers(obj[key], decode=True)
    if "sampling_resume" in obj:
        obj["sampling_resume"] = _numbers(obj["sampling_resume"], decode=True)
    return obj
