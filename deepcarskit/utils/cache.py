"""Store and verify trusted local caches using data and configuration identities."""
import hashlib
import json
import logging
import pickle
from pathlib import Path

import deepcarskit
from deepcarskit._vendor import recbole
from deepcarskit.config.provenance import RUNTIME, leaves


def _code_identity():
    return {"deepcarskit": deepcarskit.__version__, "vendored_recbole": recbole.__version__}


def identity(config, kind):
    """Identify reusable data by semantic options, input digest and loader fold.

    Args:
        config (CARSConfig): Resolved settings for the current dataset, model and task.
        kind (str): Use dataset for interactions or loaders for fold-specific loaders.

    Returns:
        dict: Versioned metadata excluding device and output settings.
    """
    source = Path(config["data_path"]) / (config["dataset"] + ".inter")
    opts = {key: value for key, value in leaves(config.final_config_dict)
            if key not in RUNTIME and key != "current_fold"}
    return dict(version=2, kind=kind, code=_code_identity(),
                options=json.loads(json.dumps(opts, default=str)),
                fold=config["current_fold"] if kind == "loaders" else None,
                source=hashlib.sha256(source.read_bytes()).hexdigest() if source.is_file() else None)


def save_cache(path, kind, obj, config):
    """Write a checksum and identity header followed by the serialized object.

    Args:
        path (str or Path): Destination file.
        kind (str): Use dataset for interactions or loaders for fold-specific loaders.
        obj (object): Pickle-compatible local dataset or loaders.
        config (CARSConfig): Resolved settings for the current dataset, model and task.

    Returns:
        None: Saves the trusted local cache.
    """
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    meta = identity(config, kind)
    meta["checksum"] = hashlib.sha256(payload).hexdigest()
    with Path(path).open("wb") as dest:
        dest.write(json.dumps(meta).encode() + b"\n")
        dest.write(payload)


def load_cache(path, kind, config):
    # Only load trusted files. A checksum detects stale/truncated data, not provenance.
    """Validate and read a cache produced by a trusted local run.

    Args:
        path (str or Path): Trusted cache file to deserialize.
        kind (str): Use dataset for interactions or loaders for fold-specific loaders.
        config (CARSConfig or None): Expected settings, or None to omit the identity
            comparison. Rebuilding an old cache requires settings.

    Returns:
        object: Deserialized dataset or loaders.

    Raises:
        ValueError: Invalid cache or missing settings for rebuilding an old cache.
    """
    with Path(path).open("rb") as src:
        meta = json.loads(src.readline())
        payload = src.read()
    code = meta.pop("code", None)
    expected = identity(config, kind) if config is not None else None
    if expected is not None:
        expected.pop("code")
    if (meta.pop("checksum", None) != hashlib.sha256(payload).hexdigest()
            or meta.get("kind") != kind or meta.get("version") != 2
            or (expected is not None and meta != expected)):
        raise ValueError(f"Invalid {kind} cache for this run/fold: {path}")
    if code == _code_identity():
        return pickle.loads(payload)
    if config is None:
        raise ValueError(f"Pass config to rebuild the outdated {kind} cache: {path}")

    # Never deserialize a pickle that refers to the old RecBole namespace.
    from deepcarskit.data import create_dataset, data_preparation

    logging.getLogger(__name__).warning(
        "Rebuilding %s cache because its code identity changed (%s -> %s): %s",
        kind, code, _code_identity(), path)
    rebuilt = create_dataset(config)
    if kind == "loaders":
        train, valid = data_preparation(config, rebuilt)
        fold = config["current_fold"]
        rebuilt = (train[fold - 1], valid[fold - 1]) if fold else (train, valid)
    save_cache(path, kind, rebuilt, config)
    return rebuilt
