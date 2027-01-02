# @Time   : 2021/12
# @Author : Yong Zheng
# @Notes  : Inherit from recbole.config

"""Resolve RecBole defaults, CARS options and task-specific output settings."""

from deepcarskit.utils.utils import get_model
from deepcarskit._vendor.recbole.config import Config
from .schema import DEFAULTS, VALID_DEFAULTS, ConfigError, merge, merge_peers, validate_keys, validate_values
from .loader import ConfigLoader, load_yaml
from pathlib import Path
from copy import deepcopy
import sys
import os
import torch


CARS_MODELS = ("FM", "DeepFM", "NeuCMF0i", "NeuCMF0w", "NeuCMFi0", "NeuCMFw0", "NeuCMFii", "NeuCMFww", "NeuMF")


OUTPUT_PRESETS = {
    "rating": dict(ranking=False, loss="mse", out_activation="leakyrelu", threshold_to_binary_label=False),
    "topn_bpr": dict(ranking=True, loss="bpr", out_activation="identity", threshold_to_binary_label=True),
    "topn_softmax": dict(ranking=True, loss="softmax", out_activation="identity", threshold_to_binary_label=True),
    "topn_bce": dict(ranking=True, loss="bce", out_activation="sigmoid", threshold_to_binary_label=True),
}


def resolve_output(c):
    """Apply output defaults and validate all explicit task overrides.

    Args:
        c (dict): Merged settings for the selected task and model.

    Returns:
        None: Fills missing entries in the supplied mapping.

    Raises:
        ValueError: The preset is unsupported or an explicit setting conflicts with it.
    """
    preset = c["output_preset"]
    if not isinstance(preset, str) or preset not in OUTPUT_PRESETS:
        raise ValueError(f"output_preset={preset!r}, allowed values: rating, topn_bce, topn_bpr, topn_softmax")
    defaults = OUTPUT_PRESETS[preset]
    if c.get("negative_sampling", {}).get("enabled"):
        if preset == "rating":
            raise ValueError("negative_sampling.enabled is incompatible with rating")
        if preset == "topn_bce":
            defaults = dict(defaults, loss="bce_logits", out_activation="identity")
    problems = []
    for key, default in defaults.items():
        actual = c.setdefault(key, default)
        allowed = (default,)
        if key == "out_activation" and preset == "rating":
            allowed = ("leakyrelu", "relu", "gelu", "identity")
        if type(actual) is not type(default) or actual not in allowed:
            problems.append(f"{key}={actual!r}, allowed values: {allowed}")
    if problems:
        raise ValueError(f"Conflicts with output_preset={preset}: " + ". ".join(problems))


class CARSConfig(Config):

    """Extend RecBole configuration with typed CARS keys and recursive overrides.

    The layers in ascending priority are RecBole defaults, CARS defaults,
    YAML files, Python settings and command-line overrides.

    Choose ``output_preset`` first. Use ``rating`` for MSE on raw ratings
    or ``topn_bce`` for observed binary labels. Enabling
    ``negative_sampling.enabled`` switches BCE to logits. ``topn_bpr``
    and ``topn_softmax`` enable sampling automatically. All sampled tasks
    use identity scores. NeuMF requires ``negative_sampling.scope`` to
    be ``user``. See :mod:`deepcarskit.config.schema` for the key index.

    Set ``threshold.strict`` to exclude ties at the relevance cutoff.
    On Top-N tasks, ``protocol_b`` computes user-weighted TEST metrics.
    Use ``protocol_b_formula`` set to ``recbole`` for the capped 3.1
    formula or keep ``carskit`` for full truth. ``report_uc_split``
    groups Protocol A by history. ``save_per_query_metrics`` controls
    paired exports. The deprecated ``save_per_uc_metrics`` alias also
    writes legacy tables and enables Protocol B for ranking.
    """
    def __init__(self, model=None, dataset=None, config_file_list=None, config_dict=None, *, read_cli=True):
        """Resolve peer definitions before RecBole constructs the effective configuration.

        Args:
            model (str or type or None): One of the nine CARS model names or classes, or
                None to use configuration layers. Defaults to ``None``.
            dataset (str or None): Local dataset name or None to resolve it from the
                configuration. Defaults to ``None``.
            config_file_list (sequence or None): UTF-8 YAML paths in the file layer, or
                None to skip it. Defaults to ``None``.
            config_dict (dict or None): Python settings overriding the file layer, or
                None for no overrides. Defaults to ``None``.
            read_cli (bool): Read command-line overrides when True, except under test
                runners. Defaults to ``True``.

        Raises:
            ConfigError: User options are unknown, conflicting or invalid.
            FileNotFoundError: A requested YAML file is unavailable.
        """
        self.read_cli = read_cli
        self.reference = None
        self.persist_splits = False
        self.layers = []
        self.file_layers = []
        if config_dict is not None and not isinstance(config_dict, dict):
            raise ConfigError("config_dict must be a mapping")
        explicit = {"model": model.__name__ if isinstance(model, type) else model, "dataset": dataset}
        options = merge_peers(config_dict or {}, {k: v for k, v in explicit.items() if v is not None})
        super().__init__(None, None, config_file_list, options)

    def _update_internal_config_dict(self, file):
        """Record each RecBole defaults file as a separate provenance layer."""
        values = super()._update_internal_config_dict(file)
        if values:
            name = Path(file).resolve().as_posix().split("/properties/")[-1]
            self.layers.append(("RecBole " + name, deepcopy(values)))
        return values

    def _load_variable_config_dict(self, config_dict):
        # Python callers supply values directly. Never evaluate their strings.
        """Copy Python options without evaluating string expressions as RecBole does."""
        return deepcopy(config_dict or {})

    def _build_yaml_loader(self):
        """Use the duplicate-aware CARS loader for RecBole configuration files."""
        return ConfigLoader

    def _load_cmd_line(self):
        """Parse dotted command-line keys as YAML values and reject conflicting peers."""
        if not self.read_cli or Path(sys.argv[0]).name in {"pytest", "py.test", "__main__.py"}:
            return {}
        options = {}
        for token in sys.argv[1:]:
            if not token.startswith("--") or "=" not in token:
                continue
            name, raw = token[2:].split("=", 1)
            value = load_yaml(raw)
            for part in reversed(name.split(".")):
                value = {part: value}
            options = merge_peers(options, value)
        return options

    def _load_config_files(self, file_list):
        """Merge user files at one priority while retaining individual source names."""
        values = {}
        for path in file_list or []:
            with open(path, encoding="utf-8") as stream:
                text = stream.read()
            data = load_yaml(text)
            if isinstance(data, dict) and text.startswith("# DeepCARSKit effective configuration"):
                # Derived values are readable in an archive but not independent inputs.
                data.pop("device", None)
                # The effective file also records inactive defaults.
                if data["output_preset"] != "topn_softmax":
                    ns = data.get("negative_sampling", {})
                    if ns.get("softmax_candidates") == "sampled":
                        ns.pop("softmax_candidates")
                prefix = "ranking" if data["ranking"] else "err"
                for key in ("metrics", "valid_metric"):
                    if data.pop(key) != data[prefix + "_" + key]:
                        raise ConfigError(f"Conflicting {key}, use {prefix}_{key} instead")
            if not isinstance(data, dict):
                raise ConfigError(f"Expected a mapping in {path}")
            self.file_layers.append((Path(path).name, data))
            values = merge_peers(values, data)
        return values

    def _merge_external_config_dict(self):
        """Apply the CARS precedence rules to YAML, Python and CLI layers."""
        values = merge(self.file_config_dict, self.variable_config_dict)
        self.external_config_dict = merge(values, self.cmd_config_dict)

    def _init_device(self):
        """Select visible GPU IDs before the first CUDA availability check."""
        c = self.final_config_dict
        if c["use_gpu"]:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(c["gpu_id"])
        enabled = c["use_gpu"] and torch.cuda.is_available()
        c["device"] = torch.device("cuda" if enabled else "cpu")

    def _load_internal_config_dict(self, model, model_class, dataset):
        # Local data names must not opt into RecBole sample dataset overrides.
        """Add CARS defaults after loading the RecBole model and dataset settings."""
        super()._load_internal_config_dict(model, model_class, "__local_cars_dataset__")

    def _set_default_parameters(self):
        # Validate the merged config before RecBole interprets unsupported options.
        """Derive the CARS metrics and split defaults before RecBole finalization."""
        try:
            self.validate_config()
            validate_values(self.final_config_dict)
        except ValueError as exc:
            args = self.final_config_dict["eval_args"]
            context = "Fold 1 failed preflight for all CV folds. " if "CV" in args.get("split", {}) else ""
            raise ConfigError(context + str(exc)) from exc
        parent = self.final_config_dict["data_path"]
        super()._set_default_parameters()
        # RecBole redirects ml-100k to its installation directory.
        c = self.final_config_dict
        c["data_path"] = os.path.join(parent, self.dataset)
        c["current_fold"] = 0
        c["tensorboard_dir"] = os.path.join(c["checkpoint_dir"], "tensorboard")

    def validate_config(self):
        """Check the supported task, split, model and execution settings.

        Returns:
            None: Rejects invalid configurations before constructing a dataset.

        Raises:
            ConfigError: A CARS option has an invalid type, name or value.
            ValueError: An unsupported sampling, evaluation or pretraining setting was
                requested.
        """
        c = self.final_config_dict
        args = c.get("eval_args", {})
        split = args.get("split", {})
        if c.get("benchmark_filename") is not None:
            raise ValueError("benchmark_filename is not supported")
        if not isinstance(split, dict) or len({"RS", "CV"}.intersection(split)) != 1 or "LS" in split:
            raise ValueError("Select exactly one split: RS or CV. LS is unsupported")
        if "RS" in split:
            ratios = split["RS"]
            if not isinstance(ratios, list) or len(ratios) != 2 or not all(
                    isinstance(x, (float, int)) and x > 0 for x in ratios):
                raise ValueError("RS requires exactly two positive ratios")

        if c.get("neg_sampling") is not None:
            raise ValueError("neg_sampling must be null")

        if args.get("mode") != "labeled":
            raise ValueError("evaluation mode must be labeled")

        if c["use_bias"] and self.model in ("FM", "DeepFM"):
            raise ConfigError("use_bias is only available for NeuCMF and NeuMF. FM and DeepFM include first-order terms.")
        if c.get("use_pretrain"):
            raise ValueError("use_pretrain is unsupported")

        if not c.get("threshold"):
            raise ValueError("threshold is required for validation sampling and labels")

        if "CV" in split:
            split.setdefault("num_processes", DEFAULTS["eval_args"]["split"]["num_processes"])
            for key, minimum in (("CV", 2), ("num_processes", 1)):
                if type(split[key]) is not int or split[key] < minimum:
                    raise ValueError(f"{key} must be an integer >= {minimum}")

    def _get_model_and_dataset(self, model, dataset):

        """Resolve the local dataset and restrict model lookup to the CARS registry."""
        if model is None:
            model = self.external_config_dict.get("model", DEFAULTS["model"])
        if not isinstance(model, (str, type)):
            raise ConfigError("model must be a CARS model name")
        final_model = model if isinstance(model, str) else model.__name__
        if final_model not in CARS_MODELS:
            raise ConfigError(f"Unsupported model {final_model!r}. CARS models: {', '.join(CARS_MODELS)}")
        final_model_class = get_model(final_model)

        final_dataset = dataset if dataset is not None else self.external_config_dict.get("dataset", DEFAULTS["dataset"])
        if not isinstance(final_dataset, str) or not final_dataset:
            raise ConfigError("dataset must be a nonempty string")
        return final_model, final_model_class, final_dataset

    def _sampling_defaults(self, config):
        """Distinguish explicit settings from defaults before resolving the loss."""
        ns = config["negative_sampling"] = dict(config["negative_sampling"])
        given = self.external_config_dict.get("negative_sampling", {})
        preset = config["output_preset"]
        if preset != "topn_softmax" and "softmax_candidates" in given:
            raise ConfigError("negative_sampling.softmax_candidates requires topn_softmax")
        if preset in ("topn_softmax", "topn_bpr"):
            if "enabled" in given and given["enabled"] is not True:
                raise ConfigError(f"negative_sampling.enabled must be true for {preset}")
            if "enabled" not in given:
                ns["enabled"] = True
                self.layers.append(("output_preset", {"negative_sampling": {"enabled": True}}))
        if config["model"] == "NeuMF":
            if "scope" in given and given["scope"] != "user":
                raise ConfigError("NeuMF requires negative_sampling.scope=user")
            if "scope" not in given:
                ns["scope"] = "user"
                self.layers.append(("model", {"negative_sampling": {"scope": "user"}}))

    def _get_final_config_dict(self):
        """Recursively combine defaults and overrides and finalize the output preset."""
        validate_keys(self.external_config_dict)
        self.layers.append(("DeepCARSKit defaults", DEFAULTS))
        self.layers.extend(self.file_layers)
        self.layers.extend([("config_dict", self.variable_config_dict), ("CLI", self.cmd_config_dict)])
        defaults = merge(self.internal_config_dict, DEFAULTS)
        final_config_dict = merge(defaults, self.external_config_dict)
        try:
            self._sampling_defaults(final_config_dict)
            resolve_output(final_config_dict)
        except ValueError as exc:
            raise ConfigError(str(exc)) from exc
        inherited = {k: final_config_dict[k] for k in OUTPUT_PRESETS[final_config_dict["output_preset"]]
                     if k not in self.external_config_dict}
        if "valid_strategy" not in self.external_config_dict.get("eval_args", {}):
            strategy = VALID_DEFAULTS[final_config_dict["output_preset"]]
            final_config_dict["eval_args"]["valid_strategy"] = strategy
            inherited["eval_args"] = {"valid_strategy": strategy}
        self.layers.append(("output_preset", inherited))
        if final_config_dict['ranking']:
            if final_config_dict["save_per_uc_metrics"] is True:
                if self.external_config_dict.get("protocol_b") is False:
                    raise ConfigError("save_per_uc_metrics=true conflicts with protocol_b=false")
                if "protocol_b" not in self.external_config_dict:
                    final_config_dict["protocol_b"] = True
                    self.layers.append(("save_per_uc_metrics", {"protocol_b": True}))
            final_config_dict['metrics'] = final_config_dict['ranking_metrics']
            final_config_dict['valid_metric'] = final_config_dict['ranking_valid_metric']
        else:
            final_config_dict['metrics'] = final_config_dict['err_metrics']
            final_config_dict['valid_metric'] = final_config_dict['err_valid_metric']
        return final_config_dict

    def get(self, key, default=None):
        """Read a resolved value with a caller-supplied fallback.

        Args:
            key (str): Top-level setting name.
            default (object): Value to return if the name is absent. Defaults to
                ``None``.

        Returns:
            object: Effective value or the fallback if absent.
        """
        return self.final_config_dict.get(key, default)
