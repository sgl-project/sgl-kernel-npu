# SPDX-License-Identifier: Apache-2.0

import torch


def prepare_mqa_candidate_blocks(candidates, counts, lengths, block_size):
    """Sum the actual visible width of each selected block."""
    col = torch.arange(candidates.size(1), device=candidates.device)
    valid = col[None, :] < counts[:, None]
    widths = (lengths[:, None] - candidates * block_size).clamp(0, block_size)
    return (
        candidates.masked_fill(~valid, torch.iinfo(torch.int32).max).contiguous(),
        widths.masked_fill(~valid, 0).sum(1, dtype=torch.int32),
    )
