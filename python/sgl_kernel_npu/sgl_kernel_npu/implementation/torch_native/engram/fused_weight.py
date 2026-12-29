"""Independent PyTorch reference for the fused Engram gate weights."""

import torch


def fused_weight(
    weight_hidden: torch.Tensor, weight_embed: torch.Tensor
) -> torch.Tensor:
    """Return the FP32 elementwise product of the two gain tensors."""
    return weight_hidden.float() * weight_embed.float()
