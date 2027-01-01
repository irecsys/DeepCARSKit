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

- Python 3.9 is required. Torch versions from 1.13.1 through the 2.8 series
  are supported. CPU and CUDA 11.7 locks use Torch 1.13.1. Only the matching
  reference environment enforces trained numerical goldens (A-066).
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

The six [examples](../examples/) include a rating run with NeuCMF biases and a
ranking run through K = 50. Both options are explicit. The defaults remain
`use_bias: false` and `topk: [10, 20, 30]`. The documented training budget
remains 50 epochs, patience 10 and evaluation every epoch. The
[configuration reference](configuration.md) covers the
accepted keys and enumerated alternatives.
