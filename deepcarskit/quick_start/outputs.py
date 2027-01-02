"""Manage run directories, provenance, trial summaries and best-result archives."""
import csv
import json
import math
import os
import uuid
import logging
import subprocess
from datetime import datetime, timezone
from enum import Enum

from deepcarskit.config.schema import ConfigError, INPUT_KEYS

import numpy as np
import yaml
from contextlib import contextmanager
from logging import getLogger
from pathlib import Path

try:
    import fcntl
except ImportError:  # Windows still has atomic replacement
    fcntl = None


@contextmanager
def _locked(root):
    """Serialize best-index updates within the output directory."""
    with (root / ".best.lock").open("a") as lock:
        if fcntl is not None:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        yield


def _atomic_write(path, payload):
    """Replace a destination using a temporary file in the same directory."""
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temp.open("xb") as stream:
            stream.write(payload)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def atomic_json(path, data):
    """Store a portable JSON record with an atomic replacement.

    Args:
        path (str or Path): Destination file.
        data (object): JSON-compatible content to write.

    Returns:
        None: Writes the JSON file.
    """
    payload = json.dumps(data, indent=2, allow_nan=False) + "\n"
    _atomic_write(path, payload.encode("utf-8"))


def write_trial(summary):
    """Record a candidate independently of the best-result archive.

    Args:
        summary (dict): Run summary containing the run directory and fold outcomes.

    Returns:
        None: Writes trial.json inside the run directory.
    """
    folder = Path(summary["run_dir"])
    folds = [dict(fold=f["fold"], status=f.get("status", "COMPLETE"),
                  best_epoch=f["best_epoch"], best_valid_score=f["best_valid_score"],
                  curve=None if not f.get("updates_per_epoch") and f["best_epoch"] is None and "status" not in f
                  else f"fold_{f['fold']}/curve.csv") for f in summary["folds"]]
    record = dict(trial_id=folder.name, status=summary.get("status", "COMPLETE"),
                  config="config.yaml", provenance="config_provenance.json",
                  log="run.log", summary="summary.json", folds=folds,
                  best_valid_score=summary.get("best_valid_score"),
                  valid_score_bigger=summary["valid_score_bigger"])
    atomic_json(folder / "trial.json", plain(record))


def write_coverage(folder, task, folds):
    """Record per-fold coverage, serializing structured counts as JSON cells.

    Args:
        folder (Path): Existing run directory.
        task (str): Output preset, one of rating, topn_bce, topn_bpr or topn_softmax.
        folds (list): Fold records in evaluation order.

    Returns:
        None: Writes coverage.csv under the run directory.
    """
    fields = ["fold", "task", *folds[0]["coverage"]]
    with (folder / "coverage.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for record in folds:
            row = {k: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v
                   for k, v in record["coverage"].items()}
            writer.writerow(dict(row, fold=record["fold"], task=task))


def _revision():
    """Identify the source revision when a Git checkout is available."""
    root = Path(__file__).resolve().parents[2]
    if (root / ".git").exists():
        try:
            return subprocess.check_output(
                ["git", "-C", str(root), "rev-parse", "HEAD"], text=True,
                stderr=subprocess.DEVNULL, timeout=5).strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return "unknown"


def _archive(config, log, score):
    """Preserve the improving run's settings, score and log in the best directory."""
    folder = Path(config["run_dir"])
    target = Path(config["output_dir"]) / "best" / config["dataset"] / config["model"]
    metric = config["valid_metric"]
    if not metric or metric in (".", "..") or Path(metric).name != metric:
        raise ValueError(f"Invalid metric path component: {metric!r}")
    dest = target / metric
    target.mkdir(parents=True, exist_ok=True)
    record = dict(score=score, direction="max" if config["valid_metric_bigger"] else "min",
                  run_id=folder.name, run_dir=str(folder), commit=_revision(),
                  timestamp=datetime.now(timezone.utc).isoformat())
    summary_path = folder / "summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        for key in ("folds", "folds_hitting_epoch_limit", "best_valid_score", "diagnostics"):
            record[key] = summary[key]
    files = {"config.yaml": (folder / "config.yaml").read_bytes(),
             "run.log": Path(log).read_bytes(),
             "best.json": (json.dumps(record, indent=2, allow_nan=False) + "\n").encode()}
    if dest.exists():
        for name, payload in files.items():
            _atomic_write(dest / name, payload)
    else:
        # Publish a first winner as one complete directory, never a partial set.
        staging = target / f".{uuid.uuid4().hex}.tmp"
        staging.mkdir()
        try:
            for name, payload in files.items():
                with (staging / name).open("xb") as stream:
                    stream.write(payload)
            os.replace(staging, dest)
        finally:
            if staging.exists():
                for name in files:
                    (staging / name).unlink(missing_ok=True)
                staging.rmdir()


def update_best_log(config, newlog, best_valid_result):
    """Update the best index under a lock only on strict VALID improvement.

    New keys contain the dataset, model, output preset, sampling signature
    and lowercase metric. Existing three-part keys remain intact.

    Args:
        config (CARSConfig): Resolved settings for the current dataset, model and task.
        newlog (str or Path): Log file of the completed run.
        best_valid_result (dict): Unrounded validation metrics keyed by lowercase name.

    Returns:
        None: Keeps previous records when the score does not improve.

    Raises:
        ValueError: The score is non-finite or the metric path is unsafe.
    """
    metric = config["valid_metric"].lower()
    score = float(best_valid_result[metric])
    if not math.isfinite(score):
        raise ValueError(f"Best score for {metric} must be finite")
    root = Path(config["output_dir"])
    root.mkdir(parents=True, exist_ok=True)
    index = root / "best_index.json"
    ns = config.get("negative_sampling", {})
    signature = "off"
    if ns.get("enabled"):
        signature = ns["scope"] + "/" + ns["low_rating_role"]
        if config["output_preset"] == "topn_softmax":
            signature += "/" + ns["softmax_candidates"]
    key = json.dumps([config["dataset"], config["model"], config["output_preset"], signature, metric],
                     separators=(",", ":"))
    with _locked(root):
        entries = json.loads(index.read_text()) if index.exists() else {}
        if key in entries:
            old = entries[key]["score"]
            if not (score > old if config["valid_metric_bigger"] else score < old):
                return
            getLogger().info(f"Best {metric}: {old} -> {score}")
        # Legacy index-only callers have no run_dir. All run() calls supply one.
        if config.get("run_dir"):
            _archive(config, newlog, score)
        entries[key] = {"score": score, "log": os.path.relpath(newlog, root)}
        atomic_json(index, entries)


def plain(value):
    """Convert nested configuration and result objects to portable values.

    Args:
        value (object): Setting or result to represent as portable data.

    Returns:
        object: JSON-compatible data with non-finite numbers represented by None.
    """
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [plain(v) for v in value]
    if isinstance(value, Enum):
        return value.name
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return str(value)


def create_run(config):
    """Create a unique directory and persist effective settings with their origins.

    Args:
        config (CARSConfig): Resolved settings for the current dataset, model and task.

    Returns:
        Path: New run directory for the dataset and model.

    Raises:
        ConfigError: A caller attempts to override isolated checkpoint paths.
        ValueError: A dataset or model name is unsafe as a path component.
    """
    if "checkpoint_dir" in config.external_config_dict:
        raise ConfigError("Run checkpoints are isolated by fold, use output_dir instead of checkpoint_dir")
    root = Path(config["output_dir"]).resolve()
    for key in ("dataset", "model"):
        value = config[key]
        if not value or value in (".", "..") or Path(value).name != value:
            raise ValueError(f"Invalid {key} path component: {value!r}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder = root / config["dataset"] / config["model"] / f"{stamp}-{uuid.uuid4().hex[:8]}"
    folder.mkdir(parents=True, exist_ok=False)
    config["run_dir"] = str(folder)
    config["checkpoint_dir"] = str(folder)
    config["save_per_uc_folder"] = str(folder)
    (folder / "tensorboard").mkdir()
    with (folder / "config.yaml").open("x", encoding="utf-8") as stream:
        # RecBole appends the dataset name on input and derives its own enums.
        stream.write("# DeepCARSKit effective configuration. Device is recorded for reference.\n")
        exported = {key: plain(config[key]) for key in INPUT_KEYS if key in config.final_config_dict
                    and key != "checkpoint_dir"}
        exported["device"] = str(config["device"])
        exported["valid_metric"] = config["valid_metric"]
        exported["metrics"] = config["metrics"]
        exported["data_path"] = str(Path(config["data_path"]).resolve().parent)
        exported["output_dir"] = str(root)
        yaml.safe_dump(exported, stream, allow_unicode=True)
    return folder


@contextmanager
def log_to(path, console=False):
    """Attach a new run log and restore the original logging state on exit.

    Args:
        path (str or Path): Destination file.
        console (bool): Also stream messages to the terminal when True. Defaults to
            ``False``.

    Yields:
        logging.Logger: Root logger with temporary file and optional stream handlers.
    """
    logger = getLogger()
    level = logger.level
    file = logging.FileHandler(path, mode="x", encoding="utf-8")
    file.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    handlers = [file]
    if console:
        handlers.append(logging.StreamHandler())
    try:
        logger.setLevel(logging.INFO)
        for handler in handlers:
            logger.addHandler(handler)
        yield logger
    finally:
        for handler in handlers:
            logger.removeHandler(handler)
            handler.close()
        logger.setLevel(level)
