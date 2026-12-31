"""Independent PyTorch reference for fill_window_and_cmp_lengths."""

import torch


def fill_window_and_cmp_lengths(
    *,
    positions,
    win_indices,
    win_lengths,
    index_topk,
    live_mask=None,
    floor=None,
    cmp_c1=None,
    cmp_c2=None,
    emit_unclamped=False
):
    width = win_indices.shape[-1]
    end = (positions.long() + 1).clamp_min(0)
    start = (end - width).clamp_min(0)
    if floor is not None:
        start = torch.maximum(start, floor.long())
    lengths = (end - start).clamp_min(0)
    if live_mask is not None:
        lengths = lengths.masked_fill(~live_mask, 0)
    offsets = torch.arange(width, device=positions.device)
    indices = start[:, None] + offsets
    win_indices[:, 0].copy_(indices.masked_fill(offsets >= lengths[:, None], -1))
    win_lengths[:, 0].copy_(lengths)
    raw = {}
    for ratio, buf in ((1, cmp_c1), (2, cmp_c2)):
        if buf is None:
            continue
        size = end // ratio
        if emit_unclamped:
            raw[ratio] = size.int()
        size = size.clamp_max(index_topk)
        if live_mask is not None:
            size = size.masked_fill(~live_mask, 0)
        buf[:, 0].copy_(size)
    return raw
