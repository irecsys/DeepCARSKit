# Evaluation and outputs

## Tasks and output presets

| `output_preset` | Target | `loss` | `out_activation` | Default VALID selection |
|---|---|---|---|---|
| `topn_bce` | Observed positive rating gives 1, otherwise 0 | `bce` | `sigmoid` | Maximize Recall@10 |
| `topn_bce` with sampling | Positive and negative training rows | `bce_logits` | `identity` | Maximize Recall@10 |
| `topn_bpr` | Positive vs each eligible negative | `bpr` | `identity` | Maximize Recall@10 |
| `topn_softmax` | Positive among sampled or full candidates | `softmax` | `identity` | Maximize Recall@10 |
| `rating` | Raw observed rating | `mse` | `leakyrelu` by default, also `relu`, `gelu` or `identity` | Minimize MAE |

The preset supplies the loss, activation, `ranking` and `threshold_to_binary_label`. Both flags are true for ranking and false for rating. Conflicting explicit choices raise a configuration error. The threshold defaults to 3 inclusive. A linear rating model can use this override.

```yaml
output_preset: rating
out_activation: identity
use_bias: true
```

All six NeuCMF models accept `use_bias`. Set it to false for the original formulation or true to add user, item and context biases before activation. NeuMF adds just user and item biases. FM and DeepFM already have first-order terms and reject the extra switch when true.

With `threshold.strict: false` (default), positives satisfy rating >= cutoff. Set it to true for rating > cutoff. This rule also controls positive VALID draws, truth sets, popularity, diagnostics and rating AUC. Rating regression fits raw values and rejects sampling. The default `topn_bce` labels every observed rating, including zeros for low ratings.

### Training negatives

Set `negative_sampling.enabled` to true for sampled BCE. BPR and softmax require it and enable it when omitted. Keep RecBole's `neg_sampling` null. Sampling changes training only. VALID and TEST still use the same warm catalog, query grouping and history masks. Popularity diagnostics count original FIT positives. See [configuration](configuration.md) for all options.

For each positive in original FIT order, draw up to `num_neg` (default 4) distinct items uniformly from ascending FIT IDs excluding PAD, UNK and all items rated under the same key. The default key uses the user and raw user-context ID (`uc`). Set `scope: user` to exclude items rated in any context for that user. NeuMF always uses user scope. A private NumPy generator uses `default_rng(SeedSequence([seed, epoch]))` with zero-based epochs before shuffling. Empty pools consume no draw.

- By default low ratings exclude items from random draws. With `low_rating_role: negative`, BCE includes each low row once, after positive groups. NeuMF discards any low user-item row that also has a positive in FIT.
- BPR and sampled softmax append distinct same-key low items in ID order outside the random budget when this option is on. Positives win conflicts across contexts under user scope. BPR averages negative log-sigmoid score differences over valid pairs. Softmax averages positive cross-entropy over groups, with padding masked and no sampling correction.
- With `softmax_candidates: full` the denominator includes the target and all eligible FIT items. Low items remain eligible under `negative` unless also positive under the key. No draws occur. Forward chunks contain at most `eval_batch_size` pairs. Explicit `num_neg` is ignored with a warning. Pools above 500 items also trigger a warning.
- If the pool is short, use all available items. BCE retains positives with zero negatives. BPR and softmax skip groups without a negative.

Unobserved items can be relevant. In a five-fold check with four draws per positive under UC scope, **2,823 of 55,372 draws (5.10%)** on DePaulMovie matched held-out positives in the same UC. On TripAdvisor the count was 42 of 160,396. These overlaps were checked after sampling. Never use held-out ratings to filter training examples.

For a trained model with sampling enabled, `summary.json` adds `loss`, `negative_sampling` (effective settings and `seed_formula`), `warnings` and `folds[].epoch_0_counts`. The first training epoch is epoch 0 for the generator and row 1 in `curve.csv`. Each active warning appears once per run, including the [bias warning](models.md#neumf-and-ranking-losses).

| Sampling column | Count for this epoch |
|---|---|
| `n_pos` | FIT positive rows before skips |
| `n_random_neg` | Random draws retained across all positives |
| `n_observed_neg` | Retained low rows for BCE or low items included per positive group for BPR and softmax |
| `n_short` | Positives with fewer random draws than requested, before adding low items |
| `n_skipped` | Positive groups left with no negative, always zero for BCE |

Full softmax has zero random draws and shortfalls. The full catalog is enumerated after applying the training mask. With sampling and checkpoint saving enabled, `fold_k/last.pth` holds the final training state before restoring the VALID winner. Use `CARSTrainer.resume_checkpoint` with the same fold and settings to resume. The loader regenerates negatives from the epoch number. Cached loaders contain no sampled rows.

## Evaluation

### Protocol A

The default `topk` is `[10, 20, 30, 40, 50]`. Include your selection cutoff when overriding it. The default VALID metric stays Recall@10 and ranking diagnostics stay at 10. Model-specific `mlp_context_pooling` defaults to `auto`. Only NeuCMF0i and NeuCMFii accept `mean` or `concat`, as described in [models](models.md).

Within each fold, the default ranking protocol gives every eligible user-context query equal weight. Average the fold scores with equal weights. Rating MAE and RMSE average errors over warm records within each fold before combining the folds. Report the available candidate counts and the number of queries with fewer than K candidates at each cutoff. Missing positions are misses and K stays fixed.

1. Average repeated (user, context, item) ratings before splitting. A literal `NA` is a condition. The compound `contexts` and `uc_id` values must agree with their component columns.
2. Default CV assigns rows within each user, shuffling with a seed and varying the starting fold. A user with one record stays in training. Two-way RS also splits within users. Select `eval_args.group_by: cold_user` only for an explicit whole-user CV experiment. The default protocol alone is used for acceptance.
3. Build FIT and VALID from each outer training partition using the same sampler for RS and CV. Learn encoding, fill values and normalization only on FIT. Unknown conditions or situations use a fixed zero vector. The raw query identity is preserved.
4. Use VALID for early stopping, tuning and the best archive. Restore the selected weights and evaluate TEST once per fold. Read `folds[].coverage` in `summary.json`, `coverage.csv` or `run.log` for counts and coverage. Both seeds are recorded in the summary and log.
5. For ranking, use FIT items. Exclude cold positives and mask same-UC FIT history plus VALID history at TEST. Skip queries with no warm positive. A tie favors the lower internal item ID. Precision keeps K even with fewer candidates. F1 uses unrounded precision and recall.
6. VALID and TEST compute MAE and RMSE only for users and items seen in FIT. Clip only out-of-range TEST predictions to the FIT rating range. Coverage includes total, warm, user-only cold, item-only cold and both cold. AUC uses all records and unclipped scores with the configured relevance rule. A single class yields a warning and NaN (`null` in JSON).

### History groups

Set `report_uc_split: true` (default false) to add `uc_split` to each fold and the overall summary for Top-N. At the selected VALID epoch, an old user-context query has at least one item in its FIT mask. At TEST the mask also includes VALID. All other queries are new. The encoded unknown token plays no role.

For each stage (`VALID` and, if enabled, `TEST`), `old` and `new` contain the evaluated query `count`, its `share` and Protocol A `metrics`. Counts pool across folds. Each group metric averages the nonempty folds equally with `math.fsum`. The summary gives their number as `folds`. A group with no observations has an empty metrics map. Overall VALID still selects the epoch. Protocol B stays unsplit. Rating logs and ignores this option.

### Summation and reproducibility

For cross-fold means and the user and fold means in protocol B, DeepCARSKit
uses `math.fsum` for correctly rounded float64 summation, then divides once
by the number of values. It preserves row order within a group, sorts group
keys and combines folds in configured order. The formula choice for Protocol B leaves these weights unchanged.

For each floating-point field, the fill value uses the same summation in
FIT row order over non-missing float64 values. An all-missing field gets
zero. Optional min-max scaling uses the filled FIT values. VALID and TEST
never contribute to these parameters. The final bits of a mean can differ
from an older array reduction even if every input is identical.

### Metric definitions

For a query, let T be its warm positive items, H(r) the number of hits through rank r, and h(r) one for a hit or zero for a miss. Missing ranks are misses. Only queries with nonempty T contribute.

| Metric | Definition |
|---|---|
| Precision@K | H(K) divided by K |
| Recall@K | H(K) divided by the size of T |
| Hit@K | One if H(K) is positive, otherwise zero |
| MRR@K | Reciprocal rank of the first hit through K, otherwise zero |
| NDCG@K | Sum h(r) / log2(r + 1) through K, divided by the same sum with hits at the first min(K, size of T) ranks |
| MAP@K | Average precision contributes the sum of h(r) H(r) / r through K, divided by min(K, size of T) |
| F1@K | Twice the product of aggregate precision and recall divided by their sum, or zero for a zero sum |
| MAE | Mean absolute prediction error on warm records |
| RMSE | Square root of the mean squared prediction error on warm records |
| AUC | Probability that a random positive has a larger raw score than a random negative, with half credit for ties |

### Inner validation

| Strategy | Rows drawn per user from the outer training partition |
|---|---|
| `positive_plus_rating` | Explicit option. Draw one uniformly random positive from any user-context pair. Top-N uses that row alone. Rating also draws one additional random remaining record of any rating for users with at least three interactions. Its VALID set is the union. |
| `positive_loo` | Top-N default. One uniformly random positive from any context, when available. |
| `rating_loo` | Rating default. One uniformly random record for users with at least two interactions. Rating accepts all ratings. Top-N restricts the pool to positives. |
| `ratio` | Floor the user count of interactions times `valid_ratio`, with a minimum of one and at most the count minus one. Top-N samples positives only. |

Each user retains at least one FIT row. Users with one interaction supply no VALID rows. The sampler rejects draws that would remove the last FIT occurrence of any item, condition within a dimension or whole context situation. It samples without replacement until it finds a safe row or exhausts the eligible pool. Coverage reports include eligibility skips, rejected draws, final skips, chosen positive and random rows, and rating distributions for FIT and VALID.

Use `evaluated_test_users_covered_share` to check how many evaluated TEST users also appear in VALID. This uses queries with warm positive items for Top-N and warm user-item records for rating. Related fields cover user-context pairs (UCs), conditions and situations. Missing TEST condition values trigger a warning. These reports have no role in selection.

## Training and early stopping

Top-N maximizes VALID Recall@10 by default. Rating minimizes raw warm VALID MAE. Set `err_valid_metric: RMSE` to minimize raw warm VALID RMSE. The metric determines the direction automatically. Training loss and ranking scores use the model outputs directly. The log shows the raw rating error used for selection and a clipped value for information only.

An evaluation resets patience only on strict improvement. A tie keeps the earlier epoch. With positive settings, patience is `stopping_step` consecutive checks, or `stopping_step * eval_step` epochs after the best check. By default training runs for up to 50 epochs and checks every epoch with patience 10. A nonpositive `eval_step` evaluates only at the last epoch. A nonpositive `stopping_step` disables early stopping. Even with `saved=False`, the trainer retains the best weights in memory and restores them before the single TEST evaluation for each fold.

Read `fold_k/curve.csv` for the one-based `epoch`, summed batch losses (`train_loss`), VALID selection score (`valid_score`), improvement flag (`is_best`) and elapsed time (`wall_seconds`). Unscheduled evaluations have empty scores. Rating curves include `clipped_valid_score` for comparison. In `summary.json`, each fold records zero-based `best_epoch` and `stop_epoch`, `best_valid_score`, `updates_per_epoch`, `early_stopped` and `hit_epoch_limit`. Checkpoint epoch fields also start at zero. The console and summary count all folds reaching the limit without early stopping, even when an earlier epoch won.

## Training diagnostics

At the end of a run, check the console or `run.log` for a line per triggered signal. Each line gives the affected fold count, fold IDs, observations and a suggested check. The `diagnostics` object in `summary.json` stores the thresholds, signals and per-fold values. Diagnostic epoch numbers are one-based. The existing `folds[].best_epoch` remains zero-based.

| Signal | How to read it |
|---|---|
| `epoch_limit` | The last epoch was best and early stopping did not trigger. Expect this in a one-epoch smoke run. |
| `early_peak` | An early-stopped fold peaked within the first five epochs. Check the VALID signal and try a lower learning rate. |
| `no_improvement` | With at least two VALID evaluations, the best selection metric improved by less than 1% over the first. Gain follows the selection direction and uses the absolute first value as denominator. An unchanged zero counts as zero gain. A gain from zero has no relative value. |
| `loss_still_decreasing` | On folds that did not early-stop, the total training loss dropped by more than 5% from the start to the end of the final 10% of completed epochs, rounded up with a minimum of two epochs. |
| `below_baseline` | On the selected VALID epoch, Recall@10 trails the FIT positive-count ranking under the same masks and tie order, or warm MAE exceeds the MAE of the FIT mean. This comparison also works when the selected reporting metrics omit Recall@10 or MAE. |
| `collapsed` | The median population standard deviation of unmasked candidate scores across VALID queries, or the population standard deviation of raw warm VALID rating predictions, is below 1e-6. |
| `diverged` | A training loss was NaN or infinite. The fold stops before the optimizer update. The remaining folds finish and the run exits with an error. Failed runs are excluded from the best index. |

These checks read the training losses and existing VALID predictions. They do not influence selection, early stopping or TEST results. The single-epoch warning alone gives no evidence that more training would improve generalization. The console prefixes optional warnings with `WARNING [underfitting]:` or `WARNING [early_peak]:`. Disable them in YAML or with `--diagnostics.enabled=false`. Non-finite loss always triggers `WARNING [divergence]:`.

```yaml
diagnostics:
  enabled: false
```

## Outputs

Every invocation creates `<output_dir>/<dataset>/<model>/<run_id>/`. The default root is `runs_out`.

| File or directory | What to check |
|---|---|
| `run.log` | Effective settings, sources, device, threads, seeds, epoch selection, coverage and warnings |
| `config.yaml` and `config_provenance.json` | Replay settings and the layers that supplied each value |
| `summary.json` | Per-fold scores and epochs, aggregate metrics, coverage and diagnostics |
| `coverage.csv` | Coverage and skip counts when TEST is evaluated, or validation coverage from the experiment API |
| `fold_k/` and `tensorboard/` | Fold log, training curve, optional checkpoint and event files |

The index key is `[dataset, model, output_preset, ns_signature, lowercase metric]`. The sampling signature is `"off"` when disabled and `scope/low_rating_role` when enabled. Softmax adds `/sampled` or `/full`. Existing three-element keys remain in place. The best directory path is unchanged.

Strictly better VALID scores update `best_index.json` at the output root and `best/<dataset>/<model>/<metric>/` with `best.json`, `config.yaml` and `run.log`. These files describe a selection made on VALID. Keep the original run directories for TEST details. Use a separate output root when the split or evaluation population changes.

### One experiment in Python

`run_experiment` accepts typed options. Its explicit output directory wins and command-line arguments are ignored. This example runs validation only.

```python
from deepcarskit.quick_start import run_experiment

if __name__ == "__main__":
    result = run_experiment(
        dict(model="FM", dataset="depaulmovie", epochs=1, use_gpu=False,
             evaluate_test=False, threads_per_process=1, seed=2022,
             eval_args={"split": {"CV": 5, "num_processes": 1}}),
        "runs_out",
    )
    print(result["run_dir"])
```

This API also writes `trial.json` and `splits.npz`. Use NumPy with `allow_pickle=False`. The split archive contains `size`, `split_seed` and ordered zero-based row indices after preprocessing and duplicate handling. Keys are `fold_k_fit`, `fold_k_valid` and, only when evaluated, `fold_k_test`. CV starts at 1 and holdout uses 0. With `evaluate_test: false`, the outer holdout stays unscored. Coverage comes from split metadata. The API keeps the selected weights in memory.

### Model selection

Keep the folds, selection metric and validation strategy fixed. Set `evaluate_test: false` during tuning. Compare mean VALID values in the direction indicated by `valid_score_bigger`. Exclude divergent trials before reading `best_valid_score`. Freeze the selected options before enabling TEST for the final assessment.

The `objective_function` entry point records each candidate in `trial.json`. With optional Hyperopt, use `deepcarskit.quick_start.CARSHyperTuning` with RecBole keywords such as `params_dict` and `fixed_config_file_list`. The adapter reports divergence as a failed trial and propagates other errors.

### Paired comparisons

With `evaluate_test: true` the two optional exports below use raw identifiers,
run and fold IDs, both seeds, task, dataset, model and atomic context tokens.
Each gzip CSV starts with a definition line. Read with `skiprows=1`,
`keep_default_na=False`, string ID columns and `float_precision="round_trip"`.

* `save_per_query_metrics` writes `fold_k/test_per_query.csv.gz` (warm truth count,
  available candidates and unrounded Protocol A metrics at each K),
  `fold_k/test_skipped.csv.gz` (reason) and `test_per_user.csv.gz` (per-user
  means of the Protocol A columns). F1 uses aggregate precision and recall.
  Exporting these files does not turn on Protocol B. The evaluated and skipped
  tables always include `uc_type` (old or new), even with group reporting off.
* `save_rating_predictions` writes `fold_k/test_predictions.csv.gz` with true, raw
  and FIT-clipped ratings plus warm-only errors. `fold_k/test_per_uc_errors.csv.gz`
  gives warm count, MAE and RMSE per UC. Blank errors mean no warm observation.

| Export | Identifier and value columns |
|---|---|
| Common run fields | `dataset`, `model`, `task`, `run_id`, `split_seed`, `seed`, `fold`, `user_id` |
| UC fields | `contexts`, `uc_id` and one column per raw context dimension |
| Per query | Common and UC fields, `uc_type`, `truth_size`, `candidates`, one `metric@k` per configured metric and cutoff |
| Skipped | Common and UC fields, `uc_type`, `skip_reason` (`no_positive` or `cold_positives_only`) |
| Per user | Common fields, per-user means of `metric@k` within a fold |
| Predictions | Common and UC fields, `item_id`, `rating`, `raw_prediction`, `reported_prediction`, `absolute_error`, `squared_error`, `warm` (1 or 0) |
| Per-UC errors | Common and UC fields, `n`, `mae`, `rmse` |

Pair models on the same split, fold, user and context. For rating, include the item identifier. Check skipped queries and cold records before applying a paired test.

For fixed comparisons, pass `reference="popularity"` (FIT positive counts)
or `reference="fit_mean"` (FIT mean rating) to `run_experiment` with the matching
preset. These predictors skip training and use the same evaluation and exports.

## Protocol B

Set `protocol_b: true` (default false) to add `protocol_b` to `summary.json` and a line to `run.log`. Top-N computes B from the same TEST hits as A, in memory. No export is required. Average eligible queries within each user, then users within a fold, then folds, giving equal weight at each step. Derive F1 from the final precision and recall. This follows CARSKit's `ucu` aggregation. Candidate sets and masks follow Protocol A.

For a query with L warm positives, AP@K sums precision at each hit through K and divides by a denominator D. NDCG@K divides discounted gain through K by ideal gain over D positions, each worth `1/log2(rank+1)`.

* `protocol_b_formula: carskit` (default) uses D = L for B.
* `protocol_b_formula: recbole` reproduces 3.1 B with D = min(K, L). Protocol A always uses this capped definition.

Only MAP and NDCG can change, and only for queries with L > K. With `evaluate_test: false`, the summary explains the omission in `protocol_b_skipped`. Rating rejects `protocol_b: true`.

The deprecated `save_per_uc_metrics: true` logs one warning and enables both B and legacy fold tables for Top-N. An explicit `protocol_b: false` conflicts with that request. Rating accepts the old flag and logs the warning without producing B.

### Offline aggregation

Use `protocol_b: true` for new runs. To read an older export, keep its per-fold CSVs alongside `summary.json`. The example creates a small export with the deprecated `save_per_uc_metrics` alias, then validates and aggregates the fold data. It requests the capped formula so the in-memory and offline definitions agree.

```python
from pathlib import Path
from deepcarskit.quick_start import run
from deepcarskit.quick_start.utils import aggregate_summary

if __name__ == "__main__":
    result = run(config_dict=dict(
        model="FM", dataset="depaulmovie", output_preset="topn_bce",
        epochs=1, use_gpu=False, seed=2022, threads_per_process=1,
        save_per_uc_metrics=True, protocol_b_formula="recbole",
    ), saved=False)
    scores = aggregate_summary(Path(result["run_dir"]) / "summary.json")
    print(scores)
```

For one fold, `deepcarskit.quick_start.utils.aggregate_one_csv(path)` accepts a `Path` to the per-UC CSV. The legacy `fold_k/<dataset>_<model>_fold<k>.csv` export uses `uid`, `ucid` and metric columns. The compressed paired exports use a different schema. Legacy tables contain capped Protocol A values, so this offline calculation cannot recover the full-truth formula for long queries.

### Comparison with CARSKit

| ID | CARSKit reference | v3 status |
|---|---|---|
| K1 | uc or ucu, default ucu | A uses uc weights, B uses ucu |
| K2 | Skip empty truth or no candidate after filtering | Skip empty warm truth, no score filter |
| K3 | Items in training | FIT items only, VALID excluded |
| K4 | Mask training in the same context | FIT and VALID at TEST |
| K5 | Strictly above threshold, example -1 | At least 3 by default, strict comparison optional |
| K6 | Discard scores at or below threshold | No score cutoff |
| K7 | Last duplicate wins | Mean before splitting |
| K8 | na is a condition with separate statistics | NA is a category distinct from padding |
| K9 | Precision divides by K | Same |
| K10 | Recall divides by truth size | Same for the retained truth |
| K11 | Ideal DCG uses the full truth | Full for B by default, capped for A or recbole B |
| K12 | AP divides by full truth size | Full for B by default, capped for A or recbole B |
| K13 | Reciprocal first-hit rank | Same |
| K14 | Empty users omitted from the mean | Only users with eligible UCs count |
| K15 | Split across records | User-stratified by default |
| K16 | Mean over folds | Same |
| K17 | No F1 report | Additional F1 when both inputs exist |
| K18 | Six decimals on display | Unrounded summary, display precision can differ |
