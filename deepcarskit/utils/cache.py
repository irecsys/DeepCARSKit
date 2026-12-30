"""Store and verify trusted local caches using data and configuration identities."""
import hashlib
import json
import pickle
from pathlib import Path

from deepcarskit.config.provenance import RUNTIME, leaves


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
    return dict(version=2, kind=kind, options=json.loads(json.dumps(opts, default=str)),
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
            comparison.

    Returns:
        object: Deserialized dataset or loaders.

    Raises:
        ValueError: The checksum, kind, format or supplied identity does not match.
    """
    with Path(path).open("rb") as src:
        meta = json.loads(src.readline())
        payload = src.read()
    if (meta.pop("checksum", None) != hashlib.sha256(payload).hexdigest()
            or meta.get("kind") != kind or meta.get("version") != 2
            or (config is not None and meta != identity(config, kind))):
        raise ValueError(f"Invalid {kind} cache for this run/fold: {path}")
    return pickle.loads(payload)
