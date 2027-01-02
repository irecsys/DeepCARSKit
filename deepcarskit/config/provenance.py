"""Track the history, source and role of each resolved configuration value."""
from collections import defaultdict

RUNTIME = frozenset("""
gpu_id use_gpu device output_dir show_progress save_dataset save_dataloaders save_per_uc_metrics
save_per_query_metrics save_rating_predictions protocol_b report_uc_split
save_per_uc_folder run_dir checkpoint_dir tensorboard_dir dataset_save_path dataloaders_save_path
threads_per_process loss_decimal_place metric_decimal_place state log_wandb wandb_project
eval_args.split.num_processes diagnostics.enabled diagnostics.early_peak_epoch diagnostics.min_rel_improvement
diagnostics.loss_tail_frac diagnostics.loss_tail_drop diagnostics.collapse_std
""".split())


def leaves(options, prefix=""):
    """Traverse nested settings and keep empty mappings as values.

    Args:
        options (dict): Configuration mapping to inspect.
        prefix (str): Dotted parent path including any trailing separator. Defaults to
            ``''``.

    Yields:
        tuple: Dotted name and value for a configuration leaf.
    """
    for name, value in options.items():
        key = prefix + str(name)
        if isinstance(value, dict) and value:
            yield from leaves(value, key + ".")
        else:
            yield key, value


def provenance(config):
    """Resolve the source and change history of each effective setting.

    Args:
        config (CARSConfig): Resolved settings for the current dataset, model and task.

    Returns:
        dict: Per-key value, source, layer history and runtime or semantic classification.
    """
    from deepcarskit.quick_start.outputs import plain

    history = defaultdict(list)
    for name, layer in config.layers:
        for key, value in leaves(layer):
            history[key].append(dict(source=name, value=plain(value)))
    result = {}
    for key, value in leaves(config.final_config_dict):
        before = history[key]
        final = plain(value)
        # Derived settings may intentionally have the same value as a
        # RecBole default. Record their owner even in that case.
        if key in ("metrics", "valid_metric", "valid_metric_bigger", "eval_type", "MODEL_TYPE",
                   "MODEL_INPUT_TYPE", "device") or not before or before[-1]["value"] != final:
            source = "runtime" if key in RUNTIME else "derived"
            if key == "gpu_id" and before:
                source = before[-1]["source"]
            before.append(dict(source=source, value=final))
        result[key] = dict(value=final, source=before[-1]["source"], history=before,
                           kind="RUNTIME" if key in RUNTIME else "SEMANTIC")
    return result
