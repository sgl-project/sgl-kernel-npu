"""Recover the highest scoring occurrence of each distinct logical key."""

import torch


def unpack_indexer_topk(selected, scores, logical, used):
    rows, _, width = selected.shape
    if not rows:
        return selected.new_empty((0, width // 2))
    capacity = logical.shape[1] * 8
    order = scores[:, 0].argsort(dim=1, descending=True)
    ranked = selected[:, 0].gather(1, order)
    valid = (ranked >= 0) & (ranked < used[:, None]) & (ranked < capacity * 2)
    tokens = (ranked // 2).masked_fill(~valid, capacity)
    rank = torch.arange(width, device=selected.device, dtype=torch.int32)
    by_token, permutation = tokens.sort(dim=1, stable=True)
    first = by_token < capacity
    first[:, 1:] &= by_token[:, 1:] != by_token[:, :-1]
    keep = torch.zeros_like(tokens).scatter_(1, permutation, first.int()).bool()
    positions = torch.where(keep, rank, width).sort(dim=1).values[:, : width // 2]
    chosen = tokens.gather(1, positions.clamp_max(width - 1).long())
    chosen = chosen.masked_fill(positions >= width, 0)
    blocks = logical.gather(1, (chosen // 8).long())
    return (blocks * 8 + chosen % 8).masked_fill(positions >= width, -1)
