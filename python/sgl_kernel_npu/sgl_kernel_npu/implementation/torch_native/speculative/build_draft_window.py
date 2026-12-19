"""Independent PyTorch reference for logical draft attention windows."""

import torch


def build_draft_window(seq_lens, window_size, block_size, *, valid_from=None):
    prefix = seq_lens.to(torch.int32)
    start = (prefix - window_size).clamp_min(0)
    if valid_from is not None:
        start = torch.maximum(start, valid_from.to(torch.int32)).minimum(prefix)

    width = ((window_size + block_size + 127) // 128) * 128
    columns = torch.arange(width, dtype=torch.int32, device=prefix.device)
    lengths = prefix - start + block_size
    positions = (start[:, None] + columns).masked_fill(columns >= lengths[:, None], -1)
    lengths = torch.where(prefix > 0, lengths, 0)
    return (
        positions.repeat_interleave(block_size, dim=0),
        lengths.repeat_interleave(block_size),
    )
