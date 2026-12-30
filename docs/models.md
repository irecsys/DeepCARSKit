# Models

![NeuCMF architecture](../images/NeuCMF.png)

Note: The figure shows the general NeuCMF architecture. MF_c and MLP_c depend on the variant NeuCMF{MF}{MLP} (0 = no context, i = individual context conditions, w = the whole context situation). Variants without context in the MF part (0i, 0w) use only the UI tower; variants without context in the MLP part (i0, w0) feed only MLP_u and MLP_i to the MLP. In i mode, each context condition has its own embedding, and a mean-pooling layer (a parameter-free average over the k condition embeddings) produces MF_c in NeuCMFi0 and NeuCMFii, and MLP_c in NeuCMFii; NeuCMF0i does not pool in the MLP and concatenates the k condition embeddings instead. In w mode, MF_c and MLP_c are a single embedding of the whole context situation, so no pooling is needed. The NeuCMF layer is a linear layer with a global bias, followed by sigmoid (Top-N, topn_bce) or LeakyReLU (rating, default). With use_bias: true (default false), user, item and context bias terms are added before the output activation.

## Fields and embeddings

FM and DeepFM use only user ID, item ID and each atomic token context dimension. The first-order, pairwise and DeepFM neural terms use the same field set. Keep `contexts` and `uc_id` in the data for query identity. The whole-situation NeuCMF branches also embed `contexts`. Extra float columns are metadata only. For example, a timestamp can order an RS split. No model uses a rating, label or float column as a feature.

Every context table fixes padding and unknown entries at zero. An unseen condition contributes a zero vector in i-mode. An unseen situation does the same in w-mode. FM and DeepFM initialize embeddings with Xavier normal. DeepFM uses Xavier normal for linear weights and zero biases. NeuCMF initializes embeddings from a normal distribution with mean zero and standard deviation 0.01, and keeps the framework defaults for linear layers.

FM treats context dimensions as separate fields and models pairwise interactions (Rendle, ICDM 2010). DeepFM combines FM and a deep branch (Guo et al., IJCAI 2017). The NeuCMF names follow [Zheng and Florez Arias, UMAP 2022, Table 2](https://doi.org/10.1145/3511047.3536404). The first suffix describes context in the factorization branch, the second describes context in the MLP. All six have user-item interactions. With context in the MF branch they also have user-context and item-context interactions.

## Inputs and widths

Let k be the number of atomic context dimensions and d the MLP embedding width. The table assumes both NeuCMF branches are enabled. UI, UC and IC denote element-wise user-item, user-context and item-context products. Each product has width `mf_embedding_size`. The prediction layer takes the products in that order followed by the final MLP vector.

| Model | Factorization inputs | Deep input and width | Pooling (MF / MLP) | Additional configuration keys |
|---|---|---|---|---|
| FM | User, item, atomic conditions | None | none / none | `double_tower` (false) |
| DeepFM | Same fields as FM | Shared embeddings, (2+k) x `embedding_size` | none / concatenation | `double_tower` (false), `mlp_hidden_size`, `dropout_prob` |
| NeuCMF0i | UI | User, item, concatenation of conditions, (2+k) x d | none / concatenation | NeuCMF settings below |
| NeuCMF0w | UI | User, item, situation, 3 x d | none / situation embedding | NeuCMF settings below |
| NeuCMFi0 | UI, UC, IC with mean pooling | User, item, 2 x d | mean-pooling / none | NeuCMF settings below |
| NeuCMFw0 | UI, UC, IC with one situation | User, item, 2 x d | situation embedding / none | NeuCMF settings below |
| NeuCMFii | UI, UC, IC with mean pooling | User, item, mean pooling of conditions, 3 x d | mean-pooling / mean-pooling | NeuCMF settings below |
| NeuCMFww | UI, UC, IC with one situation | User, item, situation, 3 x d | situation embedding / situation embedding | NeuCMF settings below |

The paper describes concatenation for i-mode. NeuCMFi0 and NeuCMFii deliberately use a mean to retain the configured embedding width for element-wise products. NeuCMF0i retains concatenation in the MLP. See also the [demo and user guide](https://doi.org/10.1145/3511047.3536417).

## Model settings

All eight read `model`, `USER_ID_FIELD`, `ITEM_ID_FIELD`, `CONTEXT_SITUATION_FIELD`, `LABEL_FIELD` or `RATING_FIELD` according to `ranking`, plus `loss`, `out_activation`, `embedding_size` and the resolved `device`. The common base reads `embedding_size`, but only the FM family uses it to set the width. FM and DeepFM already include biases in their first-order terms and reject `use_bias: true`.

Each of the six NeuCMF rows reads `mf_train`, `mlp_train`, `mf_embedding_size`, `mlp_embedding_size`, `mlp_hidden_size`, `dropout_prob`, `use_bias` and `use_pretrain`. Enable at least one tower. The constructors also read internal `mf_pretrain_path` and `mlp_pretrain_path` placeholders. These are not YAML inputs. Pretraining must remain off. NeuCMFi0 and NeuCMFw0 build only user and item tables for their MLP.

With `use_bias: true`, the i variants sum the condition biases and the w variants use a situation bias. The rating intercept then starts at the FIT mean. The [preset](evaluation.md#tasks-and-output-presets) controls the final activation for every model. Top-N uses sigmoid with BCE. Rating uses MSE with LeakyReLU by default and also accepts ReLU, GELU or identity. See the [configuration reference](configuration.md) for widths and allowed values.
