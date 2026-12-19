"""Tensor reference for per-query candidate table compaction."""

import torch


def compact_indexer_pages(
    blocks, query_offsets, kv_lengths, block_table, num_key_pages, candidate_lengths
):
    rows, _, width = blocks.shape
    if not rows:
        return tuple(blocks.new_empty(shape) for shape in [(0, width)] * 2 + [(0,)] * 2)
    row = torch.arange(rows, device=blocks.device, dtype=torch.int32)
    owner = (row[:, None] >= query_offsets[None, 1:]).sum(1)
    request = owner.clamp_max(kv_lengths.numel() - 1)
    visible = kv_lengths[request] - query_offsets[request + 1] + row + 1
    visible = visible.masked_fill(owner >= kv_lengths.numel(), 0).clamp_min(0)
    block = blocks[:, 0]
    position = torch.arange(width, device=blocks.device, dtype=torch.int32)
    capacity = block_table.shape[1] * 8
    valid = (block >= 0) & (block < capacity)
    if candidate_lengths is not None:
        valid &= position < candidate_lengths
    block = block.masked_fill(~valid, capacity)
    sorted_blocks, indices = block.sort(dim=1, stable=True)
    duplicate = torch.zeros_like(sorted_blocks)
    duplicate[:, 1:] = (sorted_blocks[:, 1:] == sorted_blocks[:, :-1]).int()
    valid &= torch.zeros_like(duplicate).scatter_(1, indices, duplicate) == 0
    block = block.clamp_max(capacity - 1)
    physical = block_table.index_select(0, request).gather(1, (block // 8).long())
    remaining = visible[:, None] - block * 8
    valid &= (remaining > 0) & (physical >= 0) & (physical < num_key_pages)
    full = valid & (remaining >= 8)
    ranks = torch.cumsum(full, dim=1, dtype=torch.int32)
    targets = torch.where(full, ranks - 1, ranks[:, -1:]).masked_fill(~valid, width)

    def compact(values):
        output = values.new_zeros((rows, width + 1))
        output.scatter_(1, targets.long(), values.masked_fill(~valid, 0))
        return output[:, :width].contiguous()

    used = remaining.clamp(0, 8).masked_fill(~valid, 0).sum(1, dtype=torch.int32) * 2
    return compact(block), compact(physical * 8 + block % 8), used, used.clamp_min(1)
