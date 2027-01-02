"""Define accepted configuration keys, defaults and validation rules.

Supply nested names as YAML mappings or as dotted command-line options.
For example, ``--threshold.strict=true`` excludes ratings equal to the
cutoff. See :class:`deepcarskit.config.configurator.CARSConfig` for how
the task and model determine defaults.

Local data and labels
~~~~~~~~~~~~~~~~~~~~~

``field_separator``, ``seq_separator``, ``dataset``, ``USER_ID_FIELD``,
``ITEM_ID_FIELD``, ``RATING_FIELD``, ``CONTEXT_SITUATION_FIELD``,
``USER_CONTEXT_FIELD``, ``LABEL_FIELD``, ``load_col``, ``threshold``,
``threshold.rating``, ``threshold.strict``, ``negative_sampling``,
``negative_sampling.enabled``, ``negative_sampling.num_neg``,
``negative_sampling.scope``, ``negative_sampling.low_rating_role``,
``negative_sampling.softmax_candidates``, ``neg_sampling``.

Devices, caching and reproducibility
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``gpu_id``, ``use_gpu``, ``show_progress``, ``save_dataset``,
``save_dataloaders``, ``seed``, ``split_seed``, ``threads_per_process``.

Model and optimization
~~~~~~~~~~~~~~~~~~~~~~

``model``, ``epochs``, ``train_batch_size``, ``eval_batch_size``, ``learner``,
``learning_rate``, ``weight_decay``, ``stopping_step``, ``clip_grad_norm``.

Architecture
~~~~~~~~~~~~

``mf_embedding_size``, ``mlp_context_pooling``, ``mlp_embedding_size``,
``mlp_hidden_size``, ``dropout_prob``, ``use_bias``, ``mf_train``,
``mlp_train``, ``embedding_size``.

Outer partitions and inner validation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``eval_args``, ``eval_args.split``, ``eval_args.split.CV``,
``eval_args.split.num_processes``, ``eval_args.split.RS``,
``eval_args.group_by``, ``eval_args.valid_strategy``, ``eval_args.valid_ratio``,
``eval_args.mode``, ``eval_args.order``, ``output_preset``, ``ranking``,
``threshold_to_binary_label``, ``loss``, ``out_activation``,
``ranking_valid_metric``, ``ranking_metrics``, ``topk``, ``err_valid_metric``,
``err_metrics``.

Training diagnostics
~~~~~~~~~~~~~~~~~~~~

``diagnostics``, ``diagnostics.enabled``, ``diagnostics.early_peak_epoch``,
``diagnostics.min_rel_improvement``, ``diagnostics.loss_tail_frac``,
``diagnostics.loss_tail_drop``, ``diagnostics.collapse_std``.

Output and reporting
~~~~~~~~~~~~~~~~~~~~

``metric_decimal_place``, ``output_dir``, ``evaluate_test``, ``protocol_b``,
``protocol_b_formula``, ``report_uc_split``, ``save_per_query_metrics``,
``save_rating_predictions``, and the deprecated alias ``save_per_uc_metrics``.

Additional recognized options
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``eval_step``, ``encoding``, ``data_path``, ``TIME_FIELD``, ``reproducibility``,
``shuffle``, ``unload_col``, ``seq_len``, ``additional_feat_suffix``,
``normalize_field``, ``normalize_all``, ``val_interval``, ``rm_dup_inter``,
``filter_inter_by_user_or_item``, ``user_inter_num_interval``,
``item_inter_num_interval``, ``alias_of_user_id``, ``alias_of_item_id``,
``benchmark_filename``, ``use_pretrain``, ``double_tower``, ``checkpoint_dir``.
"""
import codecs
import math
import re
from difflib import get_close_matches


class ConfigError(ValueError):
    """The supplied configuration cannot be executed as requested."""


# A standalone options file inherits these CARS values after RecBole loads
# the model and quick-start files. A shipped YAML setting always wins.
VALID_DEFAULTS = {"topn_bce": "positive_loo", "topn_bpr": "positive_loo",
                  "topn_softmax": "positive_loo", "rating": "rating_loo"}
DEFAULTS = {
    "model": "NeuCMF0w", "dataset": "depaulmovie", "encoding": "utf-8",
    "field_separator": ",", "seq_separator": " ", "load_col": None,
    "USER_CONTEXT_FIELD": "uc_id", "CONTEXT_SITUATION_FIELD": "contexts",
    "threshold": {"rating": 3, "strict": False}, "neg_sampling": None, "seed": 2022, "split_seed": 2022,
    "negative_sampling": {"enabled": False, "num_neg": 4, "scope": "uc",
                          "low_rating_role": "exclude", "softmax_candidates": "sampled"},
    "diagnostics": {"enabled": True, "early_peak_epoch": 5, "min_rel_improvement": .01, "loss_tail_frac": .1,
                    "loss_tail_drop": .05, "collapse_std": 1e-6},
    "epochs": 50, "train_batch_size": 500, "eval_batch_size": 409600,
    "learning_rate": 0.01, "threads_per_process": None, "shuffle": True,
    "eval_step": 1, "show_progress": False, "use_pretrain": False, "use_bias": False,
    "mf_train": True, "mlp_train": True, "double_tower": False,
    "mlp_context_pooling": "auto",
    "embedding_size": 64, "mlp_embedding_size": 64, "mf_embedding_size": 64,
    "mlp_hidden_size": [128, 64, 32], "dropout_prob": 0.1,
    "eval_args": {"split": {"CV": 5, "num_processes": 1}, "order": "RO",
                  "group_by": "user", "mode": "labeled",
                  "valid_ratio": 0.1},
    "output_preset": "topn_bce", "topk": [10, 20, 30, 40, 50],
    "ranking_metrics": ["Precision", "Recall", "NDCG", "MRR", "MAP"],
    "ranking_valid_metric": "Recall@10", "err_metrics": ["MAE", "RMSE", "AUC"],
    "protocol_b": False, "protocol_b_formula": "carskit", "report_uc_split": False,
    "save_per_query_metrics": False, "save_rating_predictions": False,
    "err_valid_metric": "MAE", "evaluate_test": True, "save_per_uc_metrics": False,
    "output_dir": "./runs_out", "metric_decimal_place": 4,
}


INPUT_KEYS = set(DEFAULTS) | set("""
gpu_id use_gpu reproducibility data_path checkpoint_dir save_dataset save_dataloaders
USER_ID_FIELD ITEM_ID_FIELD RATING_FIELD TIME_FIELD LABEL_FIELD seq_len unload_col
additional_feat_suffix normalize_field normalize_all val_interval rm_dup_inter
filter_inter_by_user_or_item user_inter_num_interval item_inter_num_interval
alias_of_user_id alias_of_item_id benchmark_filename learner stopping_step
clip_grad_norm weight_decay ranking loss out_activation threshold_to_binary_label
""".split())

ALIASES = {
    "epoch": "epochs", "lr": "learning_rate", "batch_size": "train_batch_size",
    "test_batch_size": "eval_batch_size", "dropout": "dropout_prob",
    "num_processes": "eval_args.split.num_processes", "group_by": "eval_args.group_by",
    "worker": "threads_per_process", "num_workers": "threads_per_process",
    "valid_metric": "ranking_valid_metric or err_valid_metric",
    "metrics": "ranking_metrics or err_metrics", "valid_metric_bigger": "a selection metric",
    "save_per_uc_folder": "output_dir", "loss_decimal_place": "metric_decimal_place for display",
    "dataset_save_path": "output_dir", "dataloaders_save_path": "output_dir",
}


def merge_peers(base, extra, prefix=""):
    """Merge same-priority options only when repeated values agree.

    Args:
        base (dict): Existing configuration values.
        extra (dict): Additional values at the same priority.
        prefix (str): Dotted parent path including any trailing separator. Defaults to
            ``''``.

    Returns:
        dict: Combined settings with nested mappings preserved.

    Raises:
        ConfigError: Two definitions conflict.
    """
    for key in base.keys() & extra.keys():
        left, right = base[key], extra[key]
        if isinstance(left, dict) and isinstance(right, dict):
            merge_peers(left, right, prefix + str(key) + ".")
        elif type(left) is not type(right) or left != right:
            raise ConfigError(f"Conflicting definitions of {prefix}{key}")
    return merge(base, extra)


def check_names(data, allowed, prefix=""):
    """Check each key against the allowed names at one level.

    Args:
        data (dict): Settings whose names should be checked.
        allowed (iterable): Accepted string keys at this level.
        prefix (str): Dotted parent path including any trailing separator. Defaults to
            ``''``.

    Returns:
        None: Leaves valid input unchanged.

    Raises:
        ConfigError: The input is not a mapping or contains an unknown key.
    """
    if not isinstance(data, dict):
        raise ConfigError(f"{prefix or 'configuration'} must be a mapping")
    for key in data:
        if not isinstance(key, str) or key not in allowed:
            close = get_close_matches(str(key), sorted(allowed), n=1, cutoff=0)
            raise ConfigError(f"Unknown key {prefix}{key}. Did you mean {prefix}{close[0]}?")


def validate_keys(options):
    """Validate public keys, including nested split and diagnostic options.

    Args:
        options (dict): Configuration mapping to inspect.

    Returns:
        None: Leaves accepted names unchanged.

    Raises:
        ConfigError: An unknown or obsolete name was supplied.
    """
    for key in options:
        if key in ALIASES:
            raise ConfigError(f"Unsupported key {key}, use {ALIASES[key]} instead")
    check_names(options, INPUT_KEYS)
    check_names(options.get("negative_sampling", {}), set(DEFAULTS["negative_sampling"]), "negative_sampling.")
    check_names(options.get("diagnostics", {}), set(DEFAULTS["diagnostics"]), "diagnostics.")
    args = options.get("eval_args", {})
    check_names(args, {"split", "group_by", "mode", "order", "valid_strategy", "valid_ratio"}, "eval_args.")
    check_names(args.get("split", {}), {"CV", "RS", "LS", "num_processes"}, "eval_args.split.")


def merge(base, override, path=()):
    """Recursively overlay options while treating CV and RS as alternatives.

    Args:
        base (dict): Existing configuration values.
        override (dict): Higher-priority configuration values.
        path (tuple): Parent keys used to distinguish split alternatives. Defaults to
            ``()``.

    Returns:
        dict: Merged values without changes to either source mapping.
    """
    result = dict(base)
    if path == ("eval_args", "split"):
        modes = {"CV", "RS", "LS"}
        if modes.intersection(override) and modes.intersection(base) != modes.intersection(override):
            result.clear()
    for key, value in override.items():
        if isinstance(value, dict):
            old = result.get(key)
            value = merge(old if isinstance(old, dict) else {}, value, path + (key,))
        result[key] = value
    return result


def _require(key, ok, rule):
    """Raise a configuration error naming the key and failed constraint."""
    if not ok:
        raise ConfigError(f"{key} must be {rule}")


def _finite(x):
    """Recognize finite numbers without treating booleans as integers."""
    return type(x) in (int, float) and math.isfinite(x)


def _positive(x):
    """Check for a strictly positive integer."""
    return type(x) is int and x > 0


def _text(x):
    """Require a nonempty string."""
    return isinstance(x, str) and bool(x)


def _list(value, predicate):
    """Check every element of a nonempty list with the supplied predicate."""
    return isinstance(value, list) and bool(value) and all(map(predicate, value))


def _intervals(value):
    """Validate the interval syntax used by interaction filters."""
    if not _text(value):
        return False
    for expression in value.split(";"):
        part = expression.strip()
        if len(part) < 5 or part[0] not in "([" or part[-1] not in ")]":
            return False
        try:
            lower, upper = map(float, part[1:-1].split(","))
        except ValueError:
            return False
        if not lower <= upper or lower == upper and (part[0] != "[" or part[-1] != "]"):
            return False
    return True


def validate_values(c):
    """Enforce field, metric, shape, split and runtime constraints.

    Args:
        c (dict): Merged settings for the selected task and model.

    Returns:
        None: Checks the effective settings before execution.

    Raises:
        ConfigError: A setting violates its type, range or compatibility rule.
    """
    for key in ("use_gpu", "show_progress", "save_dataset", "save_dataloaders", "save_per_uc_metrics",
                "reproducibility", "mf_train", "mlp_train", "shuffle", "use_pretrain", "normalize_all",
                "filter_inter_by_user_or_item", "double_tower", "use_bias", "evaluate_test",
                "save_per_query_metrics", "save_rating_predictions", "protocol_b", "report_uc_split"):
        if key in c and not (key == "normalize_all" and c[key] is None):
            _require(key, type(c[key]) is bool, "a boolean")
    ns = c["negative_sampling"]
    _require("negative_sampling.enabled", type(ns["enabled"]) is bool, "a boolean")
    _require("negative_sampling.num_neg", _positive(ns["num_neg"]), "an integer >= 1")
    _require("negative_sampling.scope", ns["scope"] in ("uc", "user"), "uc or user")
    _require("negative_sampling.low_rating_role", ns["low_rating_role"] in ("exclude", "negative"),
             "exclude or negative")
    _require("negative_sampling.softmax_candidates", ns["softmax_candidates"] in ("sampled", "full"),
             "sampled or full")
    _require("protocol_b_formula", c["protocol_b_formula"] in ("carskit", "recbole"), "carskit or recbole")
    if c["protocol_b"] and not c["ranking"]:
        raise ConfigError("protocol_b requires a Top-N preset")
    _require("mlp_context_pooling", c["mlp_context_pooling"] in ("auto", "mean", "concat"),
             "auto, mean or concat")
    if c["mlp_context_pooling"] != "auto" and c["model"] not in ("NeuCMF0i", "NeuCMFii"):
        raise ConfigError("mlp_context_pooling overrides require NeuCMF0i or NeuCMFii")
    if not c["mf_train"] and not c["mlp_train"]:
        raise ConfigError("Enable at least one of mf_train and mlp_train")
    for key in ("epochs", "train_batch_size", "eval_batch_size", "embedding_size",
                "mf_embedding_size", "mlp_embedding_size"):
        if key in c:
            _require(key, _positive(c[key]), "a positive integer")
    if c.get("threads_per_process") is not None:
        _require("threads_per_process", _positive(c["threads_per_process"]), "a positive integer or null")
    if isinstance(c["gpu_id"], str) and c["gpu_id"].isascii() and c["gpu_id"].isdigit():
        c["gpu_id"] = int(c["gpu_id"])
    for key in ("stopping_step", "eval_step"):
        _require(key, type(c[key]) is int, "an integer")
    for key in ("gpu_id", "seed", "split_seed", "metric_decimal_place"):
        _require(key, type(c[key]) is int and c[key] >= 0, "a non-negative integer")
    for key in ("seed", "split_seed"):
        _require(key, c[key] + c["eval_args"]["split"].get("CV", 1) < 2**32, "in range for all folds")
    diagnostic = c["diagnostics"]
    _require("diagnostics.enabled", type(diagnostic["enabled"]) is bool, "boolean")
    _require("diagnostics.early_peak_epoch", type(diagnostic["early_peak_epoch"]) is int
             and diagnostic["early_peak_epoch"] >= 0, "a non-negative integer")
    for key in ("min_rel_improvement", "loss_tail_frac", "loss_tail_drop", "collapse_std"):
        value = diagnostic[key]
        _require("diagnostics." + key, _finite(value) and value >= 0, "finite and non-negative")
    _require("diagnostics.loss_tail_frac", 0 < diagnostic["loss_tail_frac"] <= 1, "in (0, 1]")
    _require("diagnostics.loss_tail_drop", diagnostic["loss_tail_drop"] <= 1, "in [0, 1]")
    strategies = ("ratio", "positive_loo", "rating_loo", "positive_plus_rating")
    _require("valid_strategy", c["eval_args"]["valid_strategy"] in strategies, "one of " + ", ".join(strategies))
    ratio = c["eval_args"]["valid_ratio"]
    _require("valid_ratio", _finite(ratio) and 0 < ratio < 1, "between 0 and 1, exclusive")
    for key in ("dataset", "data_path", "output_dir", "field_separator", "seq_separator", "checkpoint_dir",
                "USER_ID_FIELD", "ITEM_ID_FIELD", "RATING_FIELD", "CONTEXT_SITUATION_FIELD",
                "USER_CONTEXT_FIELD", "LABEL_FIELD", "TIME_FIELD", "encoding"):
        if key in c:
            _require(key, _text(c[key]), "a non-empty string")
    _require("dataset", c["dataset"] not in (".", "..") and not re.search(r"[/\\]", c["dataset"]),
             "one directory name")
    _require("learning_rate", _finite(c["learning_rate"]) and c["learning_rate"] > 0, "finite and positive")
    _require("weight_decay", _finite(c["weight_decay"]) and c["weight_decay"] >= 0, "finite and non-negative")
    if "dropout_prob" in c:
        p = c["dropout_prob"]
        _require("dropout_prob", _finite(p) and 0 <= p <= 1, "in [0, 1]")
    _require("learner", _text(c["learner"]) and c["learner"].lower() in ("adam", "sgd", "adagrad", "rmsprop"),
             "adam, sgd, adagrad or rmsprop")
    if "mlp_hidden_size" in c:
        _require("mlp_hidden_size", _list(c["mlp_hidden_size"], _positive), "a list of positive integers")
    clip = c["clip_grad_norm"]
    if clip is not None:
        _require("clip_grad_norm", isinstance(clip, dict) and "max_norm" in clip
                 and set(clip) <= {"max_norm", "norm_type"}
                 and all(_finite(v) and v > 0 for v in clip.values()), "a positive max_norm and optional norm_type")
    _require("double_tower", not c["double_tower"], "false for the eight CARS models")
    _require("field_separator", len(c["field_separator"]) == 1, "one character")
    try:
        codecs.lookup(c["encoding"])
    except LookupError as error:
        raise ConfigError(f"Unknown encoding {c['encoding']}") from error
    if c["normalize_all"] and c["normalize_field"]:
        raise ConfigError("Conflicting normalize_all and normalize_field")
    _require("rm_dup_inter", c["rm_dup_inter"] in (None, "first", "last"), "first, last or null")
    for key in ("normalize_field", "alias_of_user_id", "alias_of_item_id", "additional_feat_suffix"):
        if c[key] is not None:
            _require(key, _list(c[key], _text), "a list of column names")
    for key in ("user_inter_num_interval", "item_inter_num_interval"):
        _require(key, _intervals(c[key]), "an interval string")
    for key in ("load_col", "unload_col", "val_interval", "seq_len"):
        if c[key] is not None:
            _require(key, isinstance(c[key], dict), "a mapping")
            for field, value in c[key].items():
                valid = {"seq_len": _positive(value), "val_interval": _intervals(value)}
                _require(key, _text(field) and valid.get(key, _list(value, _text) or value == "*"),
                         "a field mapping with valid values")
    if c["load_col"] and c["unload_col"] and c["load_col"].keys() & c["unload_col"].keys():
        raise ConfigError("Conflicting load_col and unload_col for the same source")
    threshold = c["threshold"]
    _require("threshold", isinstance(threshold, dict) and c["RATING_FIELD"] != "strict"
             and c["RATING_FIELD"] in threshold
             and all(_finite(value) for key, value in threshold.items() if key != "strict"),
             "a finite threshold keyed by the rating field (strict is reserved)")
    check_names(threshold, {c["RATING_FIELD"], "rating", "strict"}, "threshold.")
    _require("threshold.strict", type(threshold["strict"]) is bool, "a boolean")
    args = c["eval_args"]
    _require("group_by", args["group_by"] in ("user", "cold_user", "none", None),
             "user, cold_user or none")
    if args.get("group_by") == "cold_user" and "CV" not in args["split"]:
        raise ConfigError("cold_user requires CV")
    _require("order", args["order"] in (("RO", "TO") if "RS" in args["split"] else ("RO",)),
             "RO, or TO for RS")
    if "RS" in args["split"]:
        _require("RS", all(_finite(x) for x in args["split"]["RS"]) and "num_processes" not in args["split"],
                 "finite and without num_processes")
    ks = c["topk"]
    ks = [ks] if _positive(ks) else ks
    _require("topk", _list(ks, _positive) and len(set(ks)) == len(ks), "distinct positive integers")
    c["topk"] = ks
    for task, supported in (("ranking", {"recall", "ndcg", "hit", "map", "mrr", "precision"}),
                            ("err", {"mae", "rmse", "auc"})):
        key = task + "_metrics"
        names = c[key]
        _require(key, _list(names, _text) and {m.lower() for m in names} <= supported
                 and len(names) == len({m.lower() for m in names}),
                 f"a nonempty list from {sorted(supported)}")
        metric = task + "_valid_metric"
        choices = {m.lower() for m in names}
        if task == "ranking":
            choices = {f"{m}@{k}" for m in choices for k in ks}
        _require(metric, _text(c[metric]) and c[metric].lower() in choices, "one of the reported metrics")
