# Models

![NeuCMF architecture](../images/NeuCMF.png)

The two letters or digits after NeuCMF specify the context inputs to the factorization and MLP branches, in that order. `0` omits context, `i` uses individual conditions and `w` embeds the whole situation. The table below shows the default widths. Use [atomic MLP pooling](#atomic-mlp-pooling) to change how the MLP combines individual conditions.

## Fields and embeddings

FM and DeepFM use only user ID, item ID and each atomic token context dimension. The first-order, pairwise and DeepFM neural terms use the same field set. Keep `contexts` and `uc_id` in the data for query identity. The whole-situation NeuCMF branches also embed `contexts`. Extra float columns are metadata only. For example, a timestamp can order an RS split. No model uses a rating, label or float column as a feature.

Every context table fixes padding and unknown entries at zero. An unseen condition contributes a zero vector in i-mode. An unseen situation does the same in w-mode. FM and DeepFM initialize embeddings with Xavier normal. DeepFM uses Xavier normal for linear weights and zero biases. NeuCMF initializes embeddings from a normal distribution with mean zero and standard deviation 0.01, and keeps the framework defaults for linear layers.

FM treats context dimensions as separate fields and models pairwise interactions (Rendle, ICDM 2010). DeepFM combines FM and a deep branch (Guo et al., IJCAI 2017). The NeuCMF names follow [Zheng and Florez Arias, UMAP 2022, Table 2](https://doi.org/10.1145/3511047.3536404). The first suffix describes context in the factorization branch, the second describes context in the MLP. All six have user-item interactions. With context in the MF branch they also have user-context and item-context interactions.

## Inputs and widths

Let k be the number of atomic context dimensions and d the MLP embedding width. The table assumes both NeuCMF branches are enabled and `mlp_context_pooling: auto`. UI, UC and IC denote element-wise user-item, user-context and item-context products. Each product has width `mf_embedding_size`. The prediction layer takes the products in that order followed by the final MLP vector.

| Model | Factorization inputs | Deep input and width | Pooling (MF / MLP) | Additional configuration keys |
|---|---|---|---|---|
| FM | User, item, atomic conditions | None | none / none | `double_tower` (false) |
| DeepFM | Same fields as FM | Shared embeddings, (2+k) x `embedding_size` | none / concatenation | `double_tower` (false), `mlp_hidden_size`, `dropout_prob` |
| NeuMF | UI | User, item, 2 x d | none / none | Same branch switches and sizes as NeuCMF |
| NeuCMF0i | UI | User, item, concatenation of conditions, (2+k) x d | none / concatenation | NeuCMF settings below |
| NeuCMF0w | UI | User, item, situation, 3 x d | none / situation embedding | NeuCMF settings below |
| NeuCMFi0 | UI, UC, IC with mean pooling | User, item, 2 x d | mean-pooling / none | NeuCMF settings below |
| NeuCMFw0 | UI, UC, IC with one situation | User, item, 2 x d | situation embedding / none | NeuCMF settings below |
| NeuCMFii | UI, UC, IC with mean pooling | User, item, mean pooling of conditions, 3 x d | mean-pooling / mean-pooling | NeuCMF settings below |
| NeuCMFww | UI, UC, IC with one situation | User, item, situation, 3 x d | situation embedding / situation embedding | NeuCMF settings below |

The paper describes concatenation for i-mode. NeuCMFi0 and NeuCMFii deliberately use a mean to retain the configured embedding width for element-wise products. The default MLP concatenates in NeuCMF0i and averages in NeuCMFii. See also the [demo and user guide](https://doi.org/10.1145/3511047.3536417).

### Atomic MLP pooling

Only NeuCMF0i and NeuCMFii allow an explicit `mlp_context_pooling`. Use `mean` for one d-wide context vector (total MLP input 3d) or `concat` for k vectors (total input (2+k)d). These coincide for a single dimension. MF towers are unchanged. All other models require the default `auto`.

All models use the same [evaluation settings](evaluation.md). The default `threshold.strict: false` includes ratings equal to the cutoff. True excludes ties. Top-N reports A at `topk: [10, 20, 30, 40, 50]` by default. `report_uc_split` and `protocol_b` default to false. The first groups A by mask history and is ignored for rating. The second requires Top-N and reports unsplit B only with TEST. `protocol_b_formula` accepts `carskit` (default, full truth) and `recbole` (capped at K) for B's MAP and NDCG.

## NeuMF and ranking losses

NeuMF multiplies the GMF user and item embeddings elementwise. A separate MLP takes concatenated user and item embeddings. A linear head combines the active branches. Reuse the NeuCMF sizes, `dropout_prob`, `mf_train` and `mlp_train`. Enable at least one branch and leave `mlp_context_pooling: auto`. Optional biases add only user and item terms. It ignores context when scoring and uses user scope for sampling. Evaluation keeps contextual queries and masks. For **BPR-MF**, select `model: NeuMF`, `mf_train: true`, `mlp_train: false` and `output_preset: topn_bpr`. See the [BPR-MF example](../examples/depaulmovie_neumf_bpr.yaml).

BPR score differences and softmax probabilities cancel offsets shared by every candidate within a UC. These include the head intercept, user and context biases and the FM user and context linear terms. Their loss gradients are zero. With `use_bias: true` a warning reminds you that only the item bias affects these losses. Interactions with the item can still depend on the user and context.

## Declaring constant terms in a new model

When a parameter adds the same offset to every candidate in a query, the loss is independent of that offset. Separate floating-point reductions can leave a small residual gradient that Adam turns into a parameter update. To make that gradient exactly zero, override `ContextRecommender.ranking_constant_parameters()`. A model with no such terms can inherit the empty dictionary.

For a scalar intercept in a linear layer named `head`, use the name from `self.named_parameters()` relative to the model.

```python
import torch

torch.manual_seed(2022)

class ExampleHead(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.head = torch.nn.Linear(4, 1)

    def ranking_constant_parameters(self):
        return {"head.bias": self.head.bias * 0}

model = ExampleHead()
offset = model.ranking_constant_parameters()["head.bias"]
offset.sum().backward()
assert torch.count_nonzero(model.head.bias.grad) == 0
```

Return tensors with the original shape, device and dtype. Multiplication by zero preserves the gradient path. For a mixed embedding table, multiply by a mask that keeps item-dependent rows, as FM does after checking the item field. Keep any item bias active. The shared scorer supplies the wrapper prefix for `torch.func.functional_call`. Replacements apply only to BPR and softmax training. Prediction and pointwise losses use the original parameters.

## Model settings

All nine read `model`, `USER_ID_FIELD`, `ITEM_ID_FIELD`, `CONTEXT_SITUATION_FIELD`, `LABEL_FIELD` or `RATING_FIELD` according to `ranking`, plus `loss`, `out_activation`, `embedding_size` and the resolved `device`. The common base reads `embedding_size`, but only the FM family uses it to set the width. FM and DeepFM already include biases in their first-order terms and reject `use_bias: true`.

Each of the six NeuCMF rows reads `mf_train`, `mlp_train`, `mf_embedding_size`, `mlp_embedding_size`, `mlp_hidden_size`, `dropout_prob`, `use_bias` and `use_pretrain`. Enable at least one tower. The constructors also read internal `mf_pretrain_path` and `mlp_pretrain_path` placeholders. These are not YAML inputs. Pretraining must remain off. NeuCMFi0 and NeuCMFw0 build only user and item tables for their MLP.

With `use_bias: true`, the i variants sum the condition biases and the w variants use a situation bias. The rating intercept then starts at the FIT mean. The [preset](evaluation.md#tasks-and-output-presets) controls the final activation for every model. Default Top-N uses sigmoid with BCE. With sampling, all three ranking losses use raw scores. Rating uses MSE with LeakyReLU by default and also accepts ReLU, GELU or identity. See the [configuration reference](configuration.md) for widths and allowed values.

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
