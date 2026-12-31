# SPDX-License-Identifier: Apache-2.0
"""PyTorch reference implementation for row-wise radix_topk."""

import torch


def radix_topk(
    scores: torch.Tensor, k: int, *, sorted: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select the k largest values and int64 indices along the last dimension."""
    values, indices = torch.topk(scores, k, dim=-1, sorted=sorted)
    return values, indices
