# DeepCARSKit

Predict a rating or recommend a ranked list of items for a user in context. For example, a movie recommendation can depend on the time, venue and company. DeepCARSKit uses PyTorch and includes a subset of [RecBole](https://recbole.io/) 1.0.1. No separate RecBole installation is needed. See [NOTICE](NOTICE) for attribution.

- **FM** models pairwise interactions between the user, item and context fields.
- **DeepFM** shares field embeddings between FM and a neural network.
- **NeuMF** is a context-free neural matrix factorization baseline (BPR-MF with `mlp_train: false`).
- **NeuCMF** offers six ways to combine contextual matrix factorization and a multilayer perceptron.

[Quick start](#quick-start) | [Configuration](docs/configuration.md) | [Models](docs/models.md) | [Evaluation](docs/evaluation.md) | [API](docs/api/index.html) | [Migration](docs/MIGRATION.md) | [Changelog](docs/CHANGELOG.md)

## Installation

DeepCARSKit 3.2.0 supports Python 3.11 through 3.13. For exact reproduction, use Python 3.12.16 and the appropriate runtime lock. The CPU and CUDA locks target Python 3.12.16, while Python 3.11 and 3.13 install from [requirements.txt](requirements.txt). Run the Bash commands below from the repository root. The checkout includes data, examples and documentation. The wheel installs the library.

### Locked installation

Use Python 3.12.16 on Linux x86-64. The locks use pip 25.3 and PyTorch 2.10.0. Choose one runtime lock. The commands below default to [CPU](requirements-lock-cpu.txt). For [CUDA 12.6](requirements-lock-cu126.txt), set the environment variable `DCK_BUILD` to `cu126` before starting and use a compatible NVIDIA driver. Use a separate virtual environment for each build.

```bash
kind="${DCK_BUILD:-cpu}"
env_dir="${DCK_VENV:-.venv-$kind}"
python3.12 -m venv "$env_dir"
source "$env_dir/bin/activate"
python -V
python -m pip install pip==25.3
python -m pip install -r "requirements-lock-$kind.txt"
python -m pip install --no-deps -e .
python -m pip check
```

### Installation on other supported Python versions

In an activated Python 3.11, 3.12 or 3.13 environment, [setup.py](setup.py) reads the direct dependencies from [requirements.txt](requirements.txt). PyTorch 2.6 through 2.10 is supported. On Python 3.12.16, DeepCARSKit 3.2.0 passed CPU functional checks with PyTorch 2.6.0 and 2.10.0. DeepCARSKit 3.1.0 also passed these checks with PyTorch 2.7.1, 2.8.0 and 2.9.1. Training results can change between versions. Use a runtime lock above to reproduce the reference results. The NumPy, SciPy and scikit-learn versions depend on the Python version. For optional tuning, use `python -m pip install -e '.[hyperopt]'` to include Hyperopt 0.3.0 or newer.

```bash
python -m pip install -e .
```

### Check your installation

After either installation, run the following command to see the installed versions, PyTorch build, CUDA devices and cuDNN availability. A CUDA build can run with no visible GPU. This command is informational and always exits with status 0.

```bash
python check_environment.py
```

For a locked installation, expect PyTorch `2.10.0+cpu` and build `CPU`, or `2.10.0+cu126` and build `CUDA 12.6`. Both locks were tested on Python 3.12.16. To run the examples on a GPU, append `--use_gpu=true --gpu_id=0` to each training command. We recommend one training process per GPU.

A seed does not guarantee identical training across devices or PyTorch versions. Use the locked environment when comparing results.

## Prepare local data

Store each interaction file at `<data_path>/<dataset>/<dataset>.inter`. The name is case-sensitive. Missing data raises a local path error. Start with the [DePaulMovie guide](dataset/depaulmovie/README.md) or [TripAdvisor guide](dataset/tripadvisor/README.md). The default delimiter is a comma.

```text
user_id:token,item_id:token,rating:float,time:token,location:token,companion:token,contexts:token,uc_id:token
1003,tt0454876,1,Weekday,Cinema,Alone,Weekday_Cinema_Alone,1003_Weekday_Cinema_Alone
```

Keep the context dimensions in a consistent order. `contexts` identifies a complete situation and `uc_id` identifies the user and situation together, called a UC. The example joins tokens with underscores. Preserve literal `NA` values as categories. The model learns from the atomic token conditions or the situation, depending on its architecture. The label comes from the observed rating. Float columns can supply metadata such as timestamps.

## Configure a run

Edit [config.yaml](config.yaml) for a default run or pass an [example](examples/) with `--config_files`. An explicit file replaces the default file selection. Later layers override earlier ones in this order.

1. Bundled RecBole 1.0.1 properties, then DeepCARSKit defaults
2. YAML settings
3. Python `config_dict`
4. Command-line overrides such as `--epochs=5` or `--eval_args.split.num_processes=1`

Nested mappings merge by key. Repeat `--config_files` for multiple paths. Quote paths containing spaces. Conflicting values within a layer raise an error. See [all settings](docs/configuration.md) for types, defaults and alternatives.

```yaml
model: NeuCMF0w
dataset: depaulmovie
output_preset: topn_bce
epochs: 1
use_gpu: false
```

Choose `rating` for rating prediction. By default, Top-N learns from observed ratings, while optional negative sampling adds unobserved items as negatives and, by default, leaves low ratings out (`low_rating_role`). Ratings at or above the threshold (default 3) are positive. Lower ratings are negative. The default five-fold split holds out interactions within each user and selects epochs on an inner validation set. See [evaluation](docs/evaluation.md) before comparing versions.

| `output_preset` | Training target |
|---|---|
| `rating` | Predict raw ratings with MSE. |
| `topn_bce` (default) | Classify observed ratings. Ratings of 3 or higher count as positive by default. Set `negative_sampling: {enabled: true}` for BCE with logits and sampled negatives. |
| `topn_bpr` | Rank each positive above its sampled negatives. |
| `topn_softmax` | Select the positive from sampled candidates or the eligible FIT catalog. |

BPR and softmax enable `negative_sampling` automatically. Leave the separate `neg_sampling` setting null.

## Quick start

Run two CPU experiments on DePaulMovie. Each uses one epoch and five folds. The first saves ranking details for paired tests and the second saves individual rating predictions. A one-epoch run normally warns that the best epoch reached the limit.

```bash
python run.py --config_files examples/depaulmovie_topn_bce.yaml --save_per_query_metrics=true
python run.py --config_files examples/depaulmovie_rating.yaml --save_rating_predictions=true
```

Find the TEST metrics in `summary.json` in the [run directory](#outputs). For a full training budget, edit the single [config.yaml](config.yaml) and use the same entry point without the file option. It defaults to NeuCMF0w, Top-N, five folds and up to 50 epochs.

| Dataset | Top-N | Rating | Additional example |
|---|---|---|---|
| DePaulMovie | [Binary labels](examples/depaulmovie_topn_bce.yaml) | [Raw ratings](examples/depaulmovie_rating.yaml) | [Cutoffs through 50](examples/depaulmovie_topn_k50.yaml) |
| TripAdvisor | [Binary labels](examples/tripadvisor_topn_bce.yaml) | [Raw ratings](examples/tripadvisor_rating.yaml) | [NeuCMF with biases](examples/tripadvisor_neucmf_rating_bias.yaml) |

To try the other ranking objectives, substitute one of these files after `--config_files` in the first command.

- [DePaulMovie BPR with NeuCMF0w](examples/depaulmovie_topn_bpr.yaml) draws four negatives per positive by default.
- [TripAdvisor sampled softmax with FM](examples/tripadvisor_topn_softmax.yaml) uses the same training sampler.
- [DePaulMovie BPR-MF](examples/depaulmovie_neumf_bpr.yaml) uses the NeuMF factorization branch alone and excludes items rated by the user in any context.

## Outputs

Open `runs_out/<dataset>/<model>/<run_id>/` for `run.log`, the effective configuration and its provenance, `summary.json` and fold directories. A strict improvement on validation updates `best_index.json` and `best/<dataset>/<model>/<metric>/` under the output root.

Load checkpoints only from trusted sources because `torch.load` can execute code.

The commands above also write `fold_k/test_per_query.csv.gz` for Top-N and `fold_k/test_predictions.csv.gz` for rating. See [output files](docs/evaluation.md#outputs), [paired comparisons](docs/evaluation.md#paired-comparisons) and [training diagnostics](docs/evaluation.md#training-diagnostics).

## Architecture

![NeuCMF architecture](images/NeuCMF.png)

Note: The figure shows the general NeuCMF architecture. MF_c and MLP_c depend on the variant NeuCMF{MF}{MLP} (0 = no context, i = individual context conditions, w = the whole context situation). Variants without context in the MF part (0i, 0w) use only the UI tower; variants without context in the MLP part (i0, w0) feed only MLP_u and MLP_i to the MLP. In i mode, each context condition has its own embedding, and a mean-pooling layer (a parameter-free average over the k condition embeddings) produces MF_c in NeuCMFi0 and NeuCMFii, and MLP_c in NeuCMFii; NeuCMF0i does not pool in the MLP and concatenates the k condition embeddings instead. The `mlp_context_pooling` setting can override the MLP pooling of NeuCMF0i and NeuCMFii. In w mode, MF_c and MLP_c are a single embedding of the whole context situation, so no pooling is needed. The NeuCMF layer is a linear layer with a global bias, followed by sigmoid for `topn_bce`, identity for `topn_bpr`, `topn_softmax` and `topn_bce` with negative sampling, or LeakyReLU for `rating` by default. With use_bias: true (default false), user, item and context bias terms are added before the output activation.

See the [model guide](docs/models.md) for the inputs and settings of all nine models.

## API documentation

Open [docs/api/index.html](docs/api/index.html) from a local checkout in a browser. Keep the adjacent files together for offline navigation and search.

## Citation

Both papers appeared at UMAP 2022. For the library, cite the [demo and user guide](https://doi.org/10.1145/3511047.3536417). For the NeuCMF family, cite the [model paper](https://doi.org/10.1145/3511047.3536404).

```bibtex
@inproceedings{zheng2022deepcarskit,
  author = {Zheng, Yong},
  title = {{DeepCARSKit}: A Demo and User Guide},
  booktitle = {Adjunct Proceedings of the 30th ACM Conference on User Modeling, Adaptation and Personalization},
  year = {2022},
  pages = {18--21},
  doi = {10.1145/3511047.3536417}
}

@inproceedings{zheng2022neucmf,
  author = {Zheng, Yong and Florez Arias, Gonzalo},
  title = {A Family of Neural Contextual Matrix Factorization Models for Context-Aware Recommendations},
  booktitle = {Adjunct Proceedings of the 30th ACM Conference on User Modeling, Adaptation and Personalization},
  year = {2022},
  pages = {1--6},
  doi = {10.1145/3511047.3536404}
}
```

## License and contact

DeepCARSKit software is available under the [MIT License](LICENSE). See the separate [DePaulMovie notes](dataset/depaulmovie/README.md) and [TripAdvisor notes](dataset/tripadvisor/README.md) for data sources and citation details. Confirm data permissions before redistributing either dataset or its samples.

Contact [DeepCARSKit@gmail.com](mailto:DeepCARSKit@gmail.com) or open a [project issue](https://github.com/irecsys/DeepCARSKit/issues). We welcome contributions and acknowledge the support of Google Cloud Platform.
