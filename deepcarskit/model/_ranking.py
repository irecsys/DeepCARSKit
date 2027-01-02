"""Shared training scores and objectives for padded candidate lists."""
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from deepcarskit._vendor.recbole.data.interaction import Interaction


def _candidate_scores(scorer, batch, item_field, limit):
    """Score valid pairs once, with the original positive's user and context."""
    valid = batch["_ns_valid"]
    rows, cols = valid.nonzero(as_tuple=True)
    items = batch["_ns_items"][rows, cols]
    params = {f"model.{name}": replacement
              for name, replacement in scorer.model.ranking_constant_parameters().items()}

    def score(indices, ids):
        values = {k: value[indices] for k, value in batch.interaction.items()
                  if k not in ("_ns_items", "_ns_valid", item_field)}
        values[item_field] = ids
        return torch.func.functional_call(scorer, params, (Interaction(values),))

    # Bound activations as well as forward calls for large full-catalog batches.
    recompute = len(rows) > 65536 and torch.is_grad_enabled()
    if recompute:
        limit = min(limit, 65536)
    parts = []
    for index, ids in zip(rows.split(limit), items.split(limit)):
        parts.append(checkpoint(score, index, ids, use_reentrant=False) if recompute else score(index, ids))
    logits = torch.cat(parts)
    return logits.new_full(valid.shape, -torch.inf).masked_scatter(valid, logits)


def _candidate_loss(scorer, batch, *, item_field, loss, limit):
    """Average BPR over actual pairs or cross-entropy over retained positives."""
    scores = _candidate_scores(scorer, batch, item_field, limit)
    if loss == "bpr":
        valid = batch["_ns_valid"][:, 1:]
        return -F.logsigmoid((scores[:, :1] - scores[:, 1:])[valid]).mean()
    target = torch.zeros(len(scores), device=scores.device, dtype=torch.long)
    return F.cross_entropy(scores, target)
