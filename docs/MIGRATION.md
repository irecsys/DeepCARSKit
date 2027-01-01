# Migrating from 3.0.0 to 3.1.0

## Install in a fresh environment

Python 3.9 and 3.10 are no longer supported. To keep using Python 3.9,
use release 3.0.0 with its original lock. For 3.1.0,
use Python 3.11 through 3.13 and PyTorch `>=2.6,<2.11`. For exact
reproduction, choose Python 3.12.16 and the [CPU](../requirements-lock-cpu.txt)
or [CUDA 12.6](../requirements-lock-cu126.txt) lock. Both use PyTorch 2.10.0,
NumPy 2.6.0, pandas 3.1.2, SciPy 1.18.1 and scikit-learn 1.6.1.
Python 3.11 uses NumPy 2.4.6 and SciPy 1.17.1. See the
[installation guide](../README.md#installation) for the commands.
Hyperopt 0.3.0 or newer is optional for tuning.

## Check integrations and cached data

- Remove `recbole` from your installation steps. The library includes the
  required RecBole 1.0.1 code and properties under the MIT license.
  See [NOTICE](../NOTICE). Use the public DeepCARSKit imports.
- Call `deepcarskit.utils.get_model` and `get_trainer` with `FM`, `DeepFM`,
  `NeuCMF0i`, `NeuCMF0w`, `NeuCMFi0`, `NeuCMFw0`, `NeuCMFii` or `NeuCMFww`.
  Other names raise `ValueError`. All supported models use `CARSTrainer`.
- Restore trusted 3.x checkpoints with `load_data_and_model` as before.
  With the matching configuration, DeepCARSKit detects old dataset and
  loader caches, logs the change and rebuilds them without unpickling the
  old payload. Keep the original data available. Pass `config` when
  calling `load_split_dataloaders` directly.

## Compare results

All 168 one-epoch regression metrics are bit-identical between the 3.0.0 code
on PyTorch 2.8 and the 3.1.0 CPU lock. In a direct comparison, full five-fold
runs of 26 tuned configurations give identical protocol A metrics, best epochs
and stopping epochs in every fold. Cross-fold averages and protocol B user and
fold means may differ in the last one or two binary digits (at most about
2e-16), because 3.1.0 sums them with correctly rounded arithmetic.

Against the original 3.0.0 lock (PyTorch 1.13.1), changing to PyTorch 2.8
affected individual training runs (single-run MAE differences of up to 0.02327
in our checks). Across 26 tuned configurations, three-seed averages differed
by up to 0.0078 on the primary metrics and met the per-configuration
tolerances. A separate confirmatory study on 16 DePaulMovie configurations
found MAE and Recall@10 equivalent within ±0.01. To reproduce 3.0.0 results
exactly, use release 3.0.0 with its lock.

The evaluation protocols and model equations are unchanged. FIT fill values,
cross-fold means and protocol B means now use fixed-order float64 summation.
Other data or environments may show last-bit changes in reductions.
See [summation and reproducibility](evaluation.md#summation-and-reproducibility).

# Migrating from DeepCARSKit 2.0.0 to 3.0.0

Start from the new [config.yaml](../config.yaml), retrain the model and rerun
the baselines. Keep previous runs separately. Old checkpoints, caches and the
old best-log index cannot serve as version 3 results.

## Update the environment

Use Python 3.9 and RecBole 1.0.1. Torch must satisfy `>=1.13.1,<2.9`.
To reproduce the 3.0.0 installation, use the CPU or cu117 lock from tag
`3.0.0` with Python 3.9.20 and pip 25.3. Those locks pin Torch 1.13.1.
The range above describes release 3.0.0.

### Trained comparisons

The historical 3.9.20 fingerprints include pandas 1.4.4. PyTorch 2.8 CPU
uses v5-base and the approved 1.13.1 builds use v4.

A-066 limits trained comparisons to approved fingerprints. The historical
v3 checks use absolute tolerance 1e-6 and relative tolerance zero. A different Torch
random stream can change dropout and training. Other environments skip those
trained comparisons and retain the functional and invariant checks.

## Select one task

Remove conflicting legacy values of `ranking`, `loss`, `out_activation` and
`threshold_to_binary_label`. Choose one preset. An explicit override must
agree with the preset.

| Preset | Target | Loss | Activation |
|---|---|---|---|
| `topn_bce` (default) | Binary label from an observed rating at or above the threshold | `bce` | `sigmoid` |
| `rating` | Raw observed rating | `mse` | `leakyrelu` (default), `relu`, `gelu` or `identity` |

For example, use the following settings for linear rating output.

```yaml
output_preset: rating
out_activation: identity
```

Keep `neg_sampling: null`, labeled evaluation and pretraining disabled. Use one
of the eight supported models with two-way RS or CV. Three-way RS, LS,
benchmark files, ranking MSE and bounded rating activations are unsupported.
Version 3.0 rejects softmax. Set the rating threshold for validation sampling,
ranking labels and AUC. Unobserved items do not supply negative training labels.

## Translate configuration names

Precedence increases from RecBole defaults to DeepCARSKit defaults, YAML files,
`config_dict` and CLI overrides. Constructor model and dataset arguments share
the dictionary layer. Conflicting definitions within one layer raise an error.
Nested mappings merge by key. Switching between CV and RS replaces the
alternative strategy. Repeat `--config_files` for additional paths and quote
paths containing spaces.

| Previous name | Version 3 setting |
|---|---|
| `epoch`, `lr`, `batch_size` | `epochs`, `learning_rate`, `train_batch_size` |
| `test_batch_size`, `dropout` | `eval_batch_size`, `dropout_prob` |
| Top-level `num_processes`, `group_by` | `eval_args.split.num_processes`, `eval_args.group_by` |
| `metrics`, `valid_metric`, `valid_metric_bigger` | Use `ranking_metrics` and `ranking_valid_metric` or `err_metrics` and `err_valid_metric`. Direction follows the task. |
| `worker`, `num_workers` | Remove these keys. Use `threads_per_process` for computation threads. |
| `save_per_uc_folder`, `dataset_save_path`, `dataloaders_save_path` | Set `output_dir` and the appropriate save switches. |
| `loss_decimal_place` | Remove it. `metric_decimal_place` controls Protocol B log formatting. |

One process runs folds sequentially. Larger counts use spawn. Limit the total
worker threads to the available CPU cores. Rebuild caches after migration.
Cache identity includes semantic configuration, the interaction file digest
and the applicable fold.

## Reinterpret the evaluation

1. Version 1.x randomly split rows. Version 2.0.0 grouped whole users into
   held-out folds. Version 3 rotates assignments within users from seeded
   starting folds. Singletons stay in training. The experimental
   `eval_args.group_by: cold_user` option requires CV. Only the default
   within-user protocol is validated. Query populations and truth sizes
   differ across protocols.
2. Duplicate ratings for a user, context and item are averaged before splitting.
   A literal NA is distinct from padding. FIT alone supplies vocabularies
   and statistics. Unknown conditions map to a fixed zero vector while raw
   query identities stay distinct. Composite fields must agree.
3. Both split types reserve VALID within outer training. By default,
   `positive_loo` draws one positive across an eligible user's contexts for
   ranking. `rating_loo` draws one rating of any value for users with at least
   two rows. `positive_plus_rating` adds the second draw for rating users with
   at least three rows. `ratio` uses a per-user share, default 0.1. A safe
   draw retains a FIT record for the user and preserves each item, condition
   and situation. Impossible draws are counted as skips.
4. `split_seed` and `seed` default to 2022 and control partitioning and training
   separately. Select on `best_valid_score` and `best_valid_result`. A tie
   retains the earlier epoch. Patience counts evaluations. Read `test_result`
   for final performance. Set `evaluate_test: false` to withhold TEST.
5. Ranking masks FIT history for the same user and situation, adding VALID
   history for TEST. Queries without warm positives are counted and skipped.
   Only FIT items are candidates. Ties favor smaller internal IDs, and short
   lists are padded with misses. Protocol A weights queries equally. Protocol B
   averages queries within users before averaging users and folds. Only this
   aggregation is aligned with CARSKit.
6. MAE and RMSE count rows where both user and item are warm. Out-of-range
   predictions are clipped to the FIT range for TEST errors only. VALID uses
   raw errors, which can change the selected epoch. AUC uses raw scores and
   thresholded labels for the entire fold. A single class yields a warning
   and NaN, represented by null in JSON.

## Retrain the models

FM and DeepFM now take only the user, item and atomic context tokens.
Removing composite keys changes parameter shapes. Extra float columns can
supply ordering metadata. Normalization preserves raw rating targets. Context
padding and unknown rows stay zero. Evaluation restores the caller's mode even
after errors.

The six NeuCMF models preserve the paper formulation with `use_bias: false`.
When enabled, user, item and context biases enter before activation. In i mode
the condition biases are summed. In w mode each situation has one bias.
The tables start at zero. Only biased rating models initialize the output
intercept to the FIT mean rating. FM and DeepFM have first-order terms and
reject `use_bias: true`.

## Locate artifacts

Under `<output_dir>/<dataset>/<model>/<run-id>/`, inspect `run.log`,
`config.yaml`, `config_provenance.json`, `summary.json`, `coverage.csv`,
`tensorboard/` and the fold directories. The default root is `./runs_out`.
Check `evaluated_test_users_covered_share`, cold counts, skipped queries and
rating distributions. Diagnostics are informational and can be disabled in
the `diagnostics` mapping. A one-epoch budget commonly triggers an epoch-limit
warning.

Use the output root's `best_index.json` for selection history. Load only trusted
local fold caches. Checkpoints map to CPU by default. For Protocol B, use the config switch `save_per_uc_metrics: true`.
The root script was removed. Ranking runs write the scores to `run.log` and
`summary.json`. For saved per-UC files, see [offline aggregation](evaluation.md#offline-aggregation).
Missing or empty folds fail
validation. For paired TEST analyses enable `save_per_query_metrics` for
ranking or `save_rating_predictions` for rating.

## Reproduce an experiment

Start with one of the [six examples](../examples/). Keep the same split seed,
task and validation strategy across candidates. Set `evaluate_test: false`
while selecting on VALID. After choosing the configuration, enable TEST and
the matching paired export. Preserve raw identifiers when joining by fold,
user and context, and include the item for rating records.

The [bias example](../examples/tripadvisor_neucmf_rating_bias.yaml) opts in
to NeuCMF biases. The [extended ranking example](../examples/depaulmovie_topn_k50.yaml)
keeps K fixed even for short candidate lists. Report how often padding occurs.
The normal entry point rejects explicit `checkpoint_dir`. Set `output_dir`
to choose where the run and best files are written.
