# SPDX-License-Identifier: Apache-2.0

import torch


def restore_mqa_indices(indices, blocks, block_size):
    """Resolve each compact column against the selected logical block list."""
    col = indices // block_size
    selected = blocks.gather(1, col.clamp(0, blocks.size(1) - 1).long())
    valid = (
        (indices >= 0)
        & (col < blocks.size(1))
        & (selected >= 0)
        & (selected != torch.iinfo(torch.int32).max)
    )
    return indices.copy_(
        torch.where(valid, selected * block_size + indices % block_size, -1)
    )
