"""PyTorch reference for dynamic expert dispatch and physical load recording."""

import torch


def dynamic_eplb_map(
    topk_ids,
    topk_weights,
    logical_to_physical,
    replica_counts,
    *,
    rank_invariant=False,
    samples=None,
    num_token_non_padded=None,
    count_buf=None,
    replica_offsets=None,
):
    rows = torch.arange(topk_ids.shape[0], device=topk_ids.device, dtype=torch.int32)
    logical = topk_ids.long()
    counts = replica_counts[logical].int()
    choices = rows[:, None] if rank_invariant else samples.view_as(topk_ids)
    slots = choices.remainder(counts)
    if replica_offsets is not None:
        mapped = logical_to_physical[replica_offsets[logical] + slots.long()].int()
    else:
        mapped = logical_to_physical[logical, slots.long()].int()
    if num_token_non_padded is None:
        live = torch.ones_like(rows, dtype=torch.bool)
    else:
        live = rows < num_token_non_padded.reshape(())
    weights = topk_weights.masked_fill(~live[:, None], 0.0)
    if count_buf is not None:
        record = live[:, None] & (mapped >= 0) & (mapped < count_buf.numel())
        indices = mapped.masked_fill(~record, 0).long().flatten()
        count_buf.scatter_add_(0, indices, record.int().flatten())
    return mapped, weights
