"""Independent PyTorch reference for engram_offload_encode."""

import torch


def engram_offload_encode(
    ids, owners, out, count_ptr, *, table_rows, rows_per_slot, block_off
):
    flat = ids.flatten()
    valid = flat >= 0
    chunks = flat // table_rows
    if owners is not None:
        valid = valid & (chunks < owners.numel())
        chunks = owners[chunks.clamp(0, owners.numel() - 1)]
    entries = chunks * rows_per_slot + block_off + flat.remainder(table_rows)
    out[: flat.numel()].copy_(torch.where(valid, entries, 0))
    count_ptr.fill_(flat.numel())
