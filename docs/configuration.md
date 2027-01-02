# Configuration

The detailed [YAML reference](../config.yaml) gives types, ranges, alternatives and task and model restrictions for every supported setting. The library uses a single primary configuration file. Each later layer in this list can override the earlier ones.

1. RecBole 1.0.1 defaults from the bundled [overall, model, dataset and quick-start properties](../deepcarskit/_vendor/recbole/properties/).
2. DeepCARSKit defaults, including the task-dependent validation strategy.
3. YAML options. With explicit file arguments, the specified files replace the default file selection.
4. Python `config_dict`, including model and dataset constructor arguments at the same priority.
5. CLI options in the form `--key=value`. Dotted names reach nested values.

An installed RecBole package has no effect on these defaults. `deepcarskit.utils.get_model` and `get_trainer` accept only the nine [DeepCARSKit model names](models.md). Both raise `ValueError` for other names. All nine models use `CARSTrainer`.

When you load a trusted 3.x checkpoint with its configuration, the library detects older dataset and loader caches and rebuilds them from local data. Keep the source data available. Pass `config` when calling `load_split_dataloaders` directly to allow rebuilding.

Repeat `--config_files` once per path and quote names containing spaces. Different definitions of one setting within a layer raise an error. Nested mappings merge recursively. Switching between CV and RS replaces the split block. Unknown keys are rejected with suggestions where available. Inspect the resolved values and sources in `config_provenance.json`. The following override keeps the existing grouping and mode.

```yaml
eval_args:
  split: {CV: 5, num_processes: 1}
  group_by: user
split_seed: 2022
```

A file passed with `--config_files` can be a complete example or a short override of the built-in defaults. The command `python run.py --config_files examples/depaulmovie_rating.yaml --epochs=2` runs two epochs at most. The Python API accepts a mapping instead. See [running an experiment](evaluation.md#one-experiment-in-python) and [renamed options](MIGRATION.md#translate-configuration-names).

## Choosing a training objective

Use `output_preset` to derive compatible settings. When switching from observed BCE, remove explicit `loss` and `out_activation` overrides. All training samplers use FIT only. [Training negatives](evaluation.md#training-negatives) describes eligibility, warnings and per-epoch counts.

The table shows the derived defaults. The two flags are `ranking` and `threshold_to_binary_label`. The VALID columns give `eval_args.valid_strategy` and `valid_metric`. An explicit loss or flag must agree with the row. Rating also permits `relu`, `gelu` or `identity`.

| Preset | Sampling enabled | Both flags | Loss | Activation | VALID draw | VALID metric |
|---|---|---|---|---|---|---|
| rating | false | false | mse | leakyrelu | rating_loo | MAE |
| topn_bce | false | true | bce | sigmoid | positive_loo | Recall@10 |
| topn_bce | true | true | bce_logits | identity | positive_loo | Recall@10 |
| topn_bpr | true | true | bpr | identity | positive_loo | Recall@10 |
| topn_softmax | true | true | softmax | identity | positive_loo | Recall@10 |

Rating uses `err_metrics` and `err_valid_metric`. Each Top-N preset uses `ranking_metrics` and `ranking_valid_metric`. Sampling defaults off for BCE and on for BPR and softmax. For example, to use sampled softmax with user-level exclusions, set these options.

```yaml
output_preset: topn_softmax
negative_sampling:
  scope: user
  low_rating_role: negative
  softmax_candidates: sampled
  num_neg: 4
```

For full softmax set `softmax_candidates: full` and omit `num_neg`. Leave `softmax_candidates` out of every other preset, even when its value would be `sampled`. Explicit `enabled: false` conflicts with BPR and softmax. The [model guide](models.md#neumf-and-ranking-losses) covers the BPR-MF configuration.

### Resolving configuration errors

A `ConfigError` during CV preflight applies to all folds. Check the named option before retrying. Use YAML booleans for `protocol_b`, `report_uc_split`, `threshold.strict` and `negative_sampling.enabled`. Keep `threshold` keyed by the rating column and reserve `strict` for the comparison flag. Only the documented nested keys are accepted.

Keep at least one of `mf_train` and `mlp_train` true. This check applies even to models that ignore the two switches. Only NeuCMF and NeuMF allow `use_bias: true`. Only NeuCMF0i and NeuCMFii allow pooling overrides. NeuMF always requires user scope. See [training negatives](evaluation.md#training-negatives) for sampling warnings and [Protocol B](evaluation.md#protocol-b) for the deprecated export alias and its conflicts.

## GPUs and fold processes

On a shared or virtual GPU (vGPU), if several fold processes encounter
`CUBLAS_STATUS_NOT_INITIALIZED` or CUDA generator-state errors, set
`eval_args.split.num_processes` to `1` and report the error, device, driver
and process count in a [project issue](https://github.com/irecsys/DeepCARSKit/issues).

## Settings by purpose

The table gives the default when an option is omitted. Use YAML booleans `true` and `false`. A blank alternatives column means the value follows the type and constraints in the row. Numeric limits apply to finite values. The scope names the task and model family. Dotted names describe nested YAML keys. Read the [evaluation guide](evaluation.md) for the exact [sampling](evaluation.md#inner-validation) and [diagnostic](evaluation.md#training-diagnostics) rules.

### Local data and labels

| Setting | Type | Default | Alternatives | Scope | Effect and constraints |
|---|---|---|---|---|---|
| `field_separator` | string | `","` |  | Both/all | Separate fields with one character. Quote commas or use a double-quoted tab escape. |
| `seq_separator` | string | `space` |  | Both/all | Nonempty separator inside sequence columns. The fold encoder supports scalar token and float columns. |
| `dataset` | string | `depaulmovie` |  | Both/all | One local directory name without path separators. Use depaulmovie, tripadvisor or your own dataset with a matching .inter file. |
| `USER_ID_FIELD` | string | `user_id` |  | Both/all | Nonempty token column identifying a user. |
| `ITEM_ID_FIELD` | string | `item_id` |  | Both/all | Nonempty token column identifying an item. |
| `RATING_FIELD` | string | `rating` |  | Both/all | Numeric observation column. If renamed, supply the matching threshold key. |
| `CONTEXT_SITUATION_FIELD` | string | `contexts` |  | Both/all | Token for the complete situation. It must agree with the individual conditions. |
| `USER_CONTEXT_FIELD` | string | `uc_id` |  | Both/all | Composite user and situation token for grouping queries and masking history. |
| `LABEL_FIELD` | string | `label` |  | Top-N/all | Name of the generated binary target. Keep it distinct from the rating column. |
| `load_col` | null or map | `null` |  | Both/all | Read all columns with null. Otherwise map a source such as inter to a nonempty list of column names or "*" for all. |
| `threshold` | map | `{rating: 3, strict: false}` |  | Both/all | Map the rating field to a finite cutoff for labels, validation draws and rating AUC. |
| `threshold.rating` | number | `3` |  | Both/all | The cutoff for relevance is inclusive by default. The rating task still fits raw values. |
| `threshold.strict` | bool | `false` |  | Both/all | False uses rating >= cutoff. True uses rating > cutoff for all positive labels, VALID eligibility, ranking truth, coverage, popularity and AUC. The key strict is reserved. |
| `negative_sampling` | map | `see below` |  | Top-N/all | FIT sampling is independent of RecBole neg_sampling. |
| `negative_sampling.enabled` | bool | `false` |  | Top-N/all | Enable for topn_bce. Required and derived for topn_bpr and topn_softmax. Rating rejects true. |
| `negative_sampling.num_neg` | integer | `4` |  | Top-N/all | At least 1. Full softmax ignores this setting with a warning when explicit. |
| `negative_sampling.scope` | string | `uc` | uc user | Top-N/all | Exclude all rated items under the same user and raw UC or across the user. NeuMF derives user and rejects explicit uc, even with sampling off. |
| `negative_sampling.low_rating_role` | string | `exclude` | exclude negative | Top-N/all | Always exclude low ratings from random draws. Use negative to add them as observed negatives subject to the positive-wins rule. |
| `negative_sampling.softmax_candidates` | string | `sampled` | sampled full | Top-N/all | Explicit only with topn_softmax. Full includes all eligible FIT items. |
| `neg_sampling` | null | `null` |  | Both/all | Keep RecBole sampling disabled. Use negative_sampling for FIT sampling. |

### Devices, caching and reproducibility

| Setting | Type | Default | Alternatives | Scope | Effect and constraints |
|---|---|---|---|---|---|
| `gpu_id` | integer or string | `0` |  | Both/all | Nonnegative CUDA device index or quoted decimal digits. Applied before CUDA probing. |
| `use_gpu` | bool | `true` |  | Both/all | True requests CUDA with CPU fallback. False selects CPU. |
| `show_progress` | bool | `false` |  | Both/all | True displays progress bars. False suppresses them. |
| `save_dataset` | bool | `false` |  | Both/all | True saves a dataset cache. False skips that file. Only load trusted local caches. |
| `save_dataloaders` | bool | `false` |  | Both/all | True caches FIT and VALID loaders per fold. False disables loader caching. |
| `seed` | integer | `2022` |  | Both/all | Training randomness. Use a nonnegative value with seed plus fold count below 2^32. Keep split_seed fixed to reuse partitions. |
| `split_seed` | integer | `2022` |  | Both/all | Outer assignments and inner VALID draws. Nonnegative, plus fold count below 2^32. Independent of training. |
| `threads_per_process` | null or integer | `null` |  | Both/all | Null divides CPUs by CV workers, rounded down with minimum one. A positive integer sets threads per worker. |

### Model and optimization

| Setting | Type | Default | Alternatives | Scope | Effect and constraints |
|---|---|---|---|---|---|
| `model` | string | `NeuCMF0w` | FM DeepFM NeuCMF0w NeuCMFw0 NeuCMFww NeuCMF0i NeuCMFi0 NeuCMFii NeuMF | Both/all | FM uses linear and pairwise terms. DeepFM adds an MLP. NeuMF uses only users and items. NeuCMF suffixes describe MF then MLP context inputs. 0 excludes context, i uses individual conditions, w uses the whole situation. |
| `epochs` | integer | `50` |  | Both/all | Positive upper limit on passes over FIT. Early stopping may finish sooner. |
| `train_batch_size` | integer | `500` |  | Both/all | Batch size in rows for BCE and rating, or positive groups for BPR and softmax. |
| `eval_batch_size` | integer | `409600` |  | Both/all | Positive evaluation budget in scores. Ranking evaluation batches contain whole queries. Candidate training chunks are capped at this many pairs. |
| `learner` | string | `adam` | adam sgd adagrad rmsprop | Both/all | Adam uses adaptive moments, SGD uses a gradient step, Adagrad accumulates squared gradients and RMSprop smooths them. Names ignore case. |
| `learning_rate` | number | `0.01` |  | Both/all | Finite positive optimizer step size. |
| `weight_decay` | number | `0.0` |  | Both/all | Finite nonnegative optimizer regularization strength. Zero disables decay. |
| `stopping_step` | integer | `10` |  | Both/all | Positive patience counts VALID evaluations without strict improvement. Ties keep the earlier epoch. A nonpositive value disables early stopping. |
| `clip_grad_norm` | null or map | `null` |  | Both/all | Null disables gradient clipping. Otherwise supply finite positive max_norm and optional positive norm_type (default 2 for Euclidean norm). |

### Architecture

| Setting | Type | Default | Alternatives | Scope | Effect and constraints |
|---|---|---|---|---|---|
| `mf_embedding_size` | integer | `64` |  | Both/NeuCMF and NeuMF | Positive width for MF vectors when mf_train is true. |
| `mlp_context_pooling` | string | `auto` | auto mean concat | Both/NeuCMF0i+NeuCMFii | auto preserves each model. Explicit mean or concat changes only the MLP input of NeuCMF0i (default concat) or NeuCMFii (default mean). Other models require auto. |
| `mlp_embedding_size` | integer | `64` |  | Both/NeuCMF and NeuMF | Positive width for MLP input vectors when mlp_train is true. |
| `mlp_hidden_size` | list | `[128, 64, 32]` |  | Both/DeepFM, NeuCMF and NeuMF | Nonempty list of positive layer widths in order, for the active MLP. |
| `dropout_prob` | number | `0.1` |  | Both/DeepFM, NeuCMF and NeuMF | MLP dropout probability in [0, 1]. Zero retains every activation and one drops all during training. |
| `use_bias` | bool | `false` |  | Both/NeuCMF and NeuMF | False follows the papers. True adds user and item biases before activation. NeuCMF also adds context biases. Mode i sums condition biases and w uses one situation bias. The rating intercept starts at the FIT mean when enabled. FM and DeepFM reject true. |
| `mf_train` | bool | `true` |  | Both/NeuCMF and NeuMF | True builds the MF branch. False omits it and requires mlp_train. |
| `mlp_train` | bool | `true` |  | Both/NeuCMF and NeuMF | True builds the MLP branch. False omits it and requires mf_train. |
| `embedding_size` | integer | `64` |  | Both/FM and DeepFM | Positive size of the embedding shared by field interactions and any deep branch. |

### Outer partitions and inner validation

| Setting | Type | Default | Alternatives | Scope | Effect and constraints |
|---|---|---|---|---|---|
| `eval_args` | map | `within-user CV 5` |  | Both/all | Outer protocol and inner validation settings. Override individual keys recursively. |
| `eval_args.split` | map | `{CV: 5, num_processes: 1}` | CV RS | Both/all | Choose CV for rotating folds or RS for one holdout. Switching strategies replaces the split mapping. LS and three-way ratios are unsupported. |
| `eval_args.split.CV` | integer | `5` |  | Both/all | At least two folds. With group_by user, rotate each user's shuffled interactions from a seeded start. Singletons stay in training. |
| `eval_args.split.num_processes` | integer | `1` |  | Both/all | CV only. One runs serially. Larger positive integers spawn workers. Omit with RS. |
| `eval_args.split.RS` | list | `absent` |  | Both/all | Two positive finite weights for outer training and holdout, e.g. {RS: [0.8, 0.2]}. Do not combine with CV or num_processes. |
| `eval_args.group_by` | string or null | `user` | user cold_user none null | Both/all | user splits within each user (validated). cold_user holds out whole users in CV only. none or null pools all rows. |
| `eval_args.valid_strategy` | string | `task dependent` | positive_loo rating_loo positive_plus_rating ratio | Both/all | Omit to select positive_loo for all Top-N presets or rating_loo for rating. Each user needs at least two outer-training rows. positive_loo draws one random positive across all situations for ranking-focused selection. rating_loo draws one rating of any value for rating prediction and one positive for Top-N. positive_plus_rating draws one positive and, only for rating users with at least three records, one more random rating from remaining rows. Use it for the historical mixed sample. ratio requests a per-user fraction of all rows for rating or positives for ranking, subject to availability. Draws use split_seed, keep one FIT row per user, item, condition in each dimension and situation, retry without replacement and count impossible draws as skips. |
| `eval_args.valid_ratio` | number | `0.1` |  | Both/all | For ratio only. A fraction strictly between zero and one of each user's outer training size, rounded down and limited to one through size minus one before filtering. |
| `eval_args.mode` | string | `labeled` | labeled | Both/all | Only labeled is supported. Use observed labels and the warm catalog for ranking. |
| `eval_args.order` | string | `RO` | RO TO | Both/all | RO shuffles with split_seed. TO orders by TIME_FIELD for RS only and requires that field. Whole-user CV uses disjoint groups. |
| `output_preset` | string | `topn_bce` | topn_bce topn_bpr topn_softmax rating | Both/all | topn_bce defaults to binary labels, BCE and sigmoid. Sampling switches it to bce_logits and identity. rating fits raw ratings with MSE and leakyrelu by default. Conflicting overrides raise ConfigError. topn_bpr and topn_softmax enable sampling and emit raw scores. |
| `ranking` | bool | `preset` |  | Both/all | True for all ranking presets and false for rating. Omit to follow output_preset. |
| `threshold_to_binary_label` | bool | `preset` |  | Both/all | True for all ranking presets and false for rating. Omit to use the preset. |
| `loss` | string | `preset` | bce bce_logits bpr softmax mse | Both/all | With sampling, topn_bce uses bce_logits. BPR and softmax use their named losses. Rating uses mse. |
| `out_activation` | string | `preset` | sigmoid leakyrelu relu gelu identity | Both/all | Sampling requires identity. Unsampled topn_bce uses sigmoid. Rating accepts leakyrelu (default), relu, gelu or identity for a linear output. Tanh and rating sigmoid are rejected. |
| `ranking_valid_metric` | string | `Recall@10` |  | Top-N/all | Maximize a listed ranking metric at a configured K, written Name@K. Use unrounded protocol A means for selection. |
| `ranking_metrics` | list | `[Precision, Recall, NDCG, MRR, MAP]` | Precision Recall Hit MAP NDCG MRR | Top-N/all | Nonempty distinct names ignoring case. Precision measures hits per K, Recall the share of positives found, NDCG discounted gain, MRR reciprocal first rank, MAP average precision and Hit any match. Precision and Recall together also produce F1. |
| `topk` | integer or list | `[10, 20, 30, 40, 50]` |  | Top-N/all | One positive integer or distinct positive cutoffs. Short candidate lists are padded with misses, keeping K fixed. Include the cutoff of ranking_valid_metric. |
| `err_valid_metric` | string | `MAE` |  | Rating/all | Choose a reported error metric to minimize (MAE, RMSE) or AUC to maximize. VALID uses raw scores. |
| `err_metrics` | list | `[MAE, RMSE, AUC]` | MAE RMSE AUC | Rating/all | Nonempty distinct names ignoring case. MAE is mean absolute error and RMSE is root mean squared error on warm rows. AUC measures threshold discrimination on all raw scores. |

### Training diagnostics

| Setting | Type | Default | Alternatives | Scope | Effect and constraints |
|---|---|---|---|---|---|
| `diagnostics` | map | `enabled` |  | Both/all | Report training signals without changing model updates, selection or scores. |
| `diagnostics.enabled` | bool | `true` |  | Both/all | True reports optional warnings. False suppresses them. A non-finite loss still stops the fold. |
| `diagnostics.early_peak_epoch` | integer | `5` |  | Both/all | Nonnegative last one-based epoch considered early for a stopped fold. Zero disables this warning. |
| `diagnostics.min_rel_improvement` | number | `0.01` |  | Both/all | Finite nonnegative minimum relative improvement from the first evaluation, checked with at least two evaluations. |
| `diagnostics.loss_tail_frac` | number | `0.1` |  | Both/all | Last fraction of epochs in (0, 1] for the loss trend, using at least two observations when available. |
| `diagnostics.loss_tail_drop` | number | `0.05` |  | Both/all | Relative decline in [0, 1]. A larger drop warns if training reached its limit. |
| `diagnostics.collapse_std` | number | `1e-6` |  | Both/all | Finite nonnegative lower bound on prediction spread, the median per-query deviation for ranking or the rating standard deviation. |

### Output and reporting

| Setting | Type | Default | Alternatives | Scope | Effect and constraints |
|---|---|---|---|---|---|
| `metric_decimal_place` | integer | `4` |  | Top-N/all | Nonnegative decimal places for Protocol B display. Stored metrics keep their precision. |
| `output_dir` | string | `./runs_out` |  | Both/all | Nonempty root for dataset/model/run-id directories. Strict VALID improvements update best_index.json (dataset, model, preset, sampling signature off, lowercase metric) and best/dataset/model/metric with config.yaml, run.log and best.json. |
| `evaluate_test` | bool | `true` |  | Both/all | True scores the selected state once per TEST fold. False builds only FIT and VALID and omits TEST scores and exports. |
| `protocol_b` | bool | `false` |  | Top-N/all | Compute user-weighted TEST metrics in memory without requiring any export. Rating rejects true. With evaluate_test false the summary records why B was skipped. |
| `protocol_b_formula` | string | `carskit` | carskit recbole | Top-N/all | For B only, use the full warm truth size in AP and ideal DCG. recbole caps both denominators at K. |
| `report_uc_split` | bool | `false` |  | Top-N/all | Report Protocol A by nonempty or empty same-UC history at selected VALID and TEST. Rating logs and ignores true. |
| `save_per_query_metrics` | bool | `false` |  | Top-N/all | Write TEST query and skipped-query tables with uc_type, plus per-user means of Protocol A. This export does not enable Protocol B. |
| `save_rating_predictions` | bool | `false` |  | Rating/all | True writes raw and reported TEST predictions plus warm error tables. False skips these tables. |
| `save_per_uc_metrics` | bool | `false` |  | Top-N/all | Deprecated. True enables Protocol B and legacy fold exports for Top-N and conflicts with explicit protocol_b false. Rating accepts and ignores this option. True logs one warning per run. |

### Additional recognized options

| Setting | Type | Default | Alternatives | Scope | Effect and constraints |
|---|---|---|---|---|---|
| `eval_step` | integer | `1` |  | Both/all | Positive interval in epochs between VALID checks. A nonpositive value checks only at the final epoch. Use an interval within the budget for selection. |
| `encoding` | string | `utf-8` |  | Both/all | Any registered Python text codec for the local dataset. |
| `data_path` | string | `dataset/` |  | Both/all | Nonempty parent directory containing the dataset subdirectory. |
| `TIME_FIELD` | string | `timestamp` |  | Both/all | Nonempty ordering column name used by temporal RS. |
| `reproducibility` | bool | `true` |  | Both/all | True requests deterministic backend settings. False permits optimized nondeterministic kernels. |
| `shuffle` | bool | `true` |  | Both/all | True shuffles FIT each epoch. False preserves loader order. |
| `unload_col` | null or map | `null` |  | Both/all | Null excludes no columns. Map each source to a list of columns to drop. The validator also accepts "*". Avoid overlap with load_col. |
| `seq_len` | null or map | `null` |  | Both/all | Optional map of field names to positive maximum lengths. Scalar features are required by the fold encoder. |
| `additional_feat_suffix` | null or list | `null` |  | Both/all | Optional nonempty list of additional local feature suffixes for the data reader. |
| `normalize_field` | null or list | `null` |  | Both/all | Optional nonempty list of numeric metadata columns to scale using FIT. Do not combine with normalize_all. |
| `normalize_all` | bool or null | `null` |  | Both/all | True scales eligible numeric columns from FIT. False or null disables global scaling. The active target is protected. |
| `val_interval` | null or map | `null` |  | Both/all | Optional map from numeric fields to intervals such as "[1,5]". Use brackets for included endpoints, parentheses for excluded endpoints and a semicolon for a union. |
| `rm_dup_inter` | string or null | `null` | null first last | Both/all | Average duplicate ratings for each user-context-item. Null keeps the first row in source order. first and last choose the retained metadata after sorting by time if present. |
| `filter_inter_by_user_or_item` | bool | `true` |  | Both/all | True restricts interactions to IDs in provided side tables. False skips this filter. |
| `user_inter_num_interval` | string | `[0,inf)` |  | Both/all | Allowed user record counts as intervals. Use [ or ] for inclusive endpoints and ( or ) for exclusive endpoints. |
| `item_inter_num_interval` | string | `[0,inf)` |  | Both/all | Allowed item record counts using the same interval syntax. |
| `alias_of_user_id` | null or list | `null` |  | Both/all | Optional nonempty list of token fields registered as user ID aliases. |
| `alias_of_item_id` | null or list | `null` |  | Both/all | Optional nonempty list of token fields registered as item ID aliases. |
| `benchmark_filename` | null | `null` |  | Both/all | Only null is supported. The library constructs its own partitions. |
| `use_pretrain` | bool | `false` |  | Both/NeuCMF and NeuMF | Only false is supported. Train from initialization. |
| `double_tower` | bool | `false` |  | Both/all | Only false is supported for these nine models. |
| `checkpoint_dir` | string | `saved` |  | Both/all | Reserved RecBole input. The runner rejects a user override and selects a per-fold location. Set output_dir instead. |
