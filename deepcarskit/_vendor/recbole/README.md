# Private RecBole subset

These 32 Python files and five property files come from RUCAIBox
[RecBole 1.0.1](https://pypi.org/project/recbole/1.0.1/) under the
[MIT license](LICENSE). This subset is internal to DeepCARSKit.

The source archive `recbole-1.0.1.tar.gz` has SHA-256
`1b71fe36818a538cc5f773332fa856522b85b87bbeb4080790f2fb9a047d437f`.
All selected files also match the upstream wheel before the following edits.

- Redirect imports and the metric registry to this private namespace.
- Replace deprecated NumPy aliases with their Python equivalents in NumPy 1.23.
- Reject the upstream model and trainer lookups, dataset factory and optional
  XGBoost and LightGBM trainers. Use the DeepCARSKit factories instead.

The version marker, property files, license and source headers are unchanged.

## Compatibility edits (class e)

- In model/layers.py, SparseDropout constructs the same float32 COO tensor
  with torch.sparse_coo_tensor on the values' device. This replaces the
  deprecated sparse.FloatTensor constructor. The sampled mask is unchanged.

## Comment-only translation (class f)

The comment on the Laplacian matrix in model/layers.py is translated into
English. The expression and its surrounding code are unchanged.
