# 3.2.0 - 2027-01-02

Tested on Python 3.11–3.13 with PyTorch 2.6.0 and 2.10.0 (CPU) and the CUDA 12.6 lock.

## Added

- FIT-only negative sampling for BCE with logits, BPR (`topn_bpr`) and sampled or full softmax (`topn_softmax`). Observed BCE remains the default.
- Configure negative sampling with `num_neg`, `scope`, `low_rating_role` and `softmax_candidates`.
- NeuMF, a context-free baseline; BPR-MF with `mlp_train: false`.
- Three examples covering BPR, sampled softmax and BPR-MF.
- Sampling warnings, epoch counters and resumable `last.pth` checkpoints.
- `threshold.strict` for exclusive relevance cutoffs and `mlp_context_pooling` for NeuCMF0i and NeuCMFii.
- `report_uc_split` for Protocol A by history group and `uc_type` in evaluated and skipped query tables.
- `ranking_constant_parameters()` for exact zero gradients on within-query offsets under BPR and softmax.

## Changed

- With negative sampling off, Protocol A metrics, selected epochs and predictions of existing models and presets are unchanged from 3.1.0.
- Default `topk` now includes 40 and 50.
- `protocol_b` computes Top-N TEST results in memory. `save_per_query_metrics` controls file export only.
- Protocol B uses the full warm truth for MAP and NDCG. Set `protocol_b_formula: recbole` for 3.1 results.
- New `best_index.json` keys include the output preset and sampling signature.

## Deprecated

- `save_per_uc_metrics` is a deprecated alias for Protocol B with legacy fold exports.

## Fixed

- Invalid preset errors list the accepted choices without the obsolete softmax version promise.

# 3.1.0 - 2027-01-01

- Python 3.11 through 3.13 and PyTorch 2.6 through 2.10 are supported.
  Python 3.9 and 3.10 are no longer supported. Release 3.0.0 requires Python 3.9.
  The Python 3.12.16 CPU and CUDA 12.6 locks use PyTorch 2.10.0, NumPy 2.6.0,
  pandas 3.1.2, SciPy 1.18.1 and scikit-learn 1.6.1. Both builds passed
  the reference checks. Hyperopt 0.3.0 or newer is optional for tuning.
- A [bundled MIT-licensed subset](../NOTICE) of RecBole 1.0.1 supplies the
  required code and settings. A separate RecBole installation is unnecessary.
  `get_model` and `get_trainer` now accept only DeepCARSKit model names.
- With the matching configuration, loading a trusted 3.x checkpoint
  automatically rebuilds old dataset and loader caches.
- Data loading handles copy-on-write, missing values, string IDs and
  read-only array storage explicitly. Fixed-order float64 summation is used
  for FIT fill values, cross-fold summaries and protocol B user means.
- On the one-epoch regression check, the 3.0.0 code on PyTorch 2.8 and the
  3.1.0 CPU lock match on all 168 metrics. For 26 tuned configurations,
  all five folds match on protocol A metrics, best and stopping epochs.
  Cross-fold averages and protocol B means can differ in the last bits.
  Switching from the original PyTorch 1.13.1 lock to 2.8 changed single-run
  MAE by up to about 0.02. A confirmatory check of 16 DePaulMovie
  configurations found MAE and Recall@10 equivalent within ±0.01.
  See the [migration guide](MIGRATION.md) for the comparison and exact locks.

# DeepCARSKit 3.0.0

Version 3 changes the evaluation population and how training epochs are chosen.
Retrain models and recompute baselines before comparing results. See the
[migration guide](MIGRATION.md) and the [configuration reference](configuration.md).

## Evaluation and data

- The default split holds out records within each user. Version 2.0.0 used
  whole-user CV, which left the test users unseen during training. Ratio splits
  and CV now draw an inner validation set from each outer training partition.
  The split seed is independent of the training seed.
- Top-N validation draws an eligible positive per user. Rating validation draws
  an eligible rating of any value. Redraws protect training coverage of items,
  individual conditions and situations. Each fold records coverage and skips.
- Epoch selection uses unrounded VALID metrics and strict improvement. Patience
  counts evaluations. The selected weights are restored even without a disk
  checkpoint. Each outer TEST is scored once when enabled.
- Repeated ratings of the same user, situation and item are averaged before
  splitting. Literal NA is a category. Composite keys are checked. Only FIT
  determines the vocabulary, imputation values and normalization statistics.
- Ranking uses warm items and same-context history masks. Ties favor smaller
  internal item IDs. Missing positions count as misses at the requested cutoff.
  Protocol B reads only the current run, rejects missing or invalid fold data
  and aggregates unrounded observations.
- MAE and RMSE use warm user-item records. Only TEST errors use predictions
  clipped to the FIT rating range. VALID uses raw predictions. AUC uses raw
  scores and thresholded truth across the fold.
- The TripAdvisor description now matches the user count in the distributed
  interactions. The data file did not change.

## Models and training

- Explicit output presets validate the target, loss and activation before
  training. Raw ratings remain unchanged by normalization. Ranking learns from
  observed feedback without sampling unobserved items.
- FM and DeepFM use the user, item and individual categorical conditions.
  Composite IDs and extra numeric metadata do not enter these feature vectors.
- NeuCMF0i registers its condition embeddings and concatenates them in the MLP.
  NeuCMFi0 and NeuCMFii use mean pooling. Context tables keep padding and
  unknown embeddings at zero. Inactive branches no longer allocate parameters.
- All six NeuCMF variants support optional user, item and context biases.
  The switch defaults to off.
- Evaluation restores the previous training mode even on exceptions. FM
  offsets, full-sort masks and collected tensors follow the scoring device.
- Training curves, selected epochs and optional diagnostics expose early
  peaks, exhausted budgets, small improvements, falling loss, weak baselines,
  collapsed predictions and divergence. FIT popularity is counted before
  shuffling. A non-finite loss stops the affected fold and marks the run
  divergent after the remaining folds finish.

## Configuration and outputs

- Release 3.0.0 required Python 3.9. Its CPU and CUDA 11.7 locks used
  PyTorch 1.13.1 for reproducible comparisons.
- Nested options merge recursively. Unknown names, conflicting definitions,
  unsupported features and invalid values raise errors. The YAML loader handles
  scientific notation and repeated file arguments accept paths with spaces.
  Missing local data produces a path error.
- One worker runs serially. Multiple workers use spawn and explicit thread
  limits. Device selection precedes CUDA probing. Loaders materialize batches
  of indices to reduce interprocess file descriptors.
- Every run has its own directory, resolved configuration and provenance.
  Cache identity uses semantic settings and fold information. Checkpoints use
  explicit device mapping. Best-result updates use the selection direction,
  atomic writes and normal file permissions.
- The experiment API can persist splits and withhold TEST during selection.
  Optional compressed tables preserve per-query metrics, skipped queries,
  per-user averages, rating predictions and user-context errors for paired
  analyses. These exports default to off.

## Examples and verification

The original examples included a rating run with NeuCMF biases and a
ranking run through K = 50. See the [current examples](../examples/) and
[configuration reference](configuration.md) for supported settings.
