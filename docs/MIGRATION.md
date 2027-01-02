# Migrating from 3.1.0 to 3.2.0

## Update configurations

- Existing rating and observed-only `topn_bce` runs need no sampling settings. To opt in, use `negative_sampling: {enabled: true}` for BCE or select `topn_bpr` or `topn_softmax`. Remove explicit sigmoid and BCE overrides when switching. Keep `neg_sampling: null`. For BPR and softmax, `train_batch_size` counts positives.
- `topn_softmax` is now available. Choose `negative_sampling.softmax_candidates: sampled` (default) or `full`. With full softmax omit `num_neg`. Only softmax accepts `softmax_candidates`.
- Keep at least one of `mf_train` and `mlp_train` enabled. As in 3.1, configuration validation rejects two disabled branches before training.
- NeuMF ignores context in the score. Omit `negative_sampling.scope` or set it to `user`. Keep `mlp_context_pooling: auto`.
- The default is now `topk: [10, 20, 30, 40, 50]`. Set `topk: [10, 20, 30]` for the previous columns. Selection still defaults to Recall@10.
- Set `protocol_b: true` for Top-N TEST results. In 3.1, `save_per_query_metrics: true` also produced Protocol B. In 3.2 it controls file export only. Keep both switches if you need both outputs.
- Set `protocol_b_formula: recbole` to reproduce the 3.1 summary. The new `carskit` default uses the full warm truth length in MAP and ideal DCG, even when it exceeds K.
- The deprecated `save_per_uc_metrics: true` still produces legacy Top-N tables and enables B. Remove an explicit `protocol_b: false` when using the alias. Rating ignores the alias with a warning.
- Query and skipped CSVs add `uc_type` (old or new). Select columns by name. To see Protocol A by history group at selected VALID and TEST, set `report_uc_split: true`.
- New `best_index.json` entries use `[dataset, model, output_preset, ns_signature, lowercase metric]`. The signature is `off` by default, otherwise `scope/low_rating_role` with a final `/sampled` or `/full` for softmax. Existing three-part entries remain readable and unchanged.
- `threshold.strict` defaults to false. Enable it to require a rating strictly above the cutoff wherever relevance is used.
- `mlp_context_pooling: auto` retains NeuCMF0i concatenation and NeuCMFii averaging. Only these two models allow `mean` and `concat`. Changing the MLP width requires compatible weights.

## Switching an existing ranking run

Start with the [BPR example](../examples/depaulmovie_topn_bpr.yaml) or [sampled softmax example](../examples/tripadvisor_topn_softmax.yaml). Keep the data, `split_seed`, relevance rule and evaluation cutoffs fixed for paired comparisons. Refit when changing the objective. Sampling replaces probability outputs with raw ranking scores and changes the training rows and number of updates. Existing per-query masking and validation selection still apply.

For custom models, declare within-query additive constants in [ranking_constant_parameters()](models.md#declaring-constant-terms-in-a-new-model) for exact zero loss gradients under BPR and softmax. The inherited mapping is empty.

When parsing sampled runs, read the five additional [curve counters](evaluation.md#training-negatives) by name and the initial counts in `folds[].epoch_0_counts`. If saving checkpoints, resume sampled training from `last.pth`. Use `checkpoint.pth` for the selected model.

## Compare results

With negative sampling off, Protocol A results for existing models and presets are unchanged. We checked the 26 tuned 3.1 configurations across all five folds, with three epochs per fold. The new K = 40 and K = 50 columns are additional. They do not change scores at the previous cutoffs.

For Protocol B, NDCG and MAP can change only for queries with more warm positives than K. Set `protocol_b_formula: recbole` to reproduce the 3.1 numbers.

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
  These were the 3.1 choices. Version 3.2 also accepts `NeuMF`. All supported models use `CARSTrainer`.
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

Release 3.0.0 used Python 3.9 and a separate RecBole 1.0.1 installation.
For historical comparisons its CPU and cu117 locks pinned PyTorch 1.13.1.
For current installations follow the [installation guide](../README.md#installation).
Changing the PyTorch random stream can affect dropout and training results.

## Select one task

The two presets below describe 3.0. For current choices see [training objectives](configuration.md#choosing-a-training-objective). Remove conflicting legacy values of `ranking`, `loss`, `out_activation` and
`threshold_to_binary_label`. Choose one preset. An explicit override must
agree with the preset.

| Preset | Target | Loss | Activation |
|---|---|---|---|
| `topn_bce` (default) | Binary label from an observed rating at or above the threshold | `bce` | `sigmoid` |
| `rating` | Raw observed rating | `mse` | `leakyrelu` (default), `relu`, `gelu` or `identity` |

For a linear rating output, use the following settings.

```yaml
output_preset: rating
out_activation: identity
```

Keep `neg_sampling: null`, use labeled evaluation and disable pretraining. Use two-way RS or CV. Three-way RS, LS,
benchmark files, ranking MSE and bounded rating activations are unsupported.
Set the rating threshold for validation sampling, ranking labels and AUC.
The original BCE preset used observed labels only.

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
local fold caches. Checkpoints map to CPU by default. For Protocol B in 3.2, set `protocol_b: true`. The deprecated alias `save_per_uc_metrics: true` also writes legacy files.
The root script was removed. Ranking runs write the scores to `run.log` and
`summary.json`. For saved per-UC files, see [offline aggregation](evaluation.md#offline-aggregation).
Missing or empty folds fail
validation. For paired TEST analyses enable `save_per_query_metrics` for
ranking or `save_rating_predictions` for rating.

## Reproduce an experiment

Start with one of the [nine examples](../examples/). Keep the same split seed,
task and validation strategy across candidates. Set `evaluate_test: false`
while selecting on VALID. After choosing the configuration, enable TEST and
the matching paired export. Preserve raw identifiers when joining by fold,
user and context, and include the item for rating records.

The [bias example](../examples/tripadvisor_neucmf_rating_bias.yaml) opts in
to NeuCMF biases. The [extended ranking example](../examples/depaulmovie_topn_k50.yaml)
keeps K fixed even for short candidate lists. Report how often padding occurs.
The normal entry point rejects explicit `checkpoint_dir`. Set `output_dir`
to choose where the run and best files are written.
