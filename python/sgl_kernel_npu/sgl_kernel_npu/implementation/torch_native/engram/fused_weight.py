"""Independent PyTorch reference for the fused Engram gate weights."""

import torch


def fused_weight(
    weight_hidden: torch.Tensor, weight_embed: torch.Tensor
) -> torch.Tensor:
    """Return the FP32 elementwise product of the two gain tensors."""
    if not isinstance(weight_hidden, torch.Tensor) or not isinstance(
        weight_embed, torch.Tensor
    ):
        raise ValueError("fused_weight requires two tensors")
    if weight_hidden.shape != weight_embed.shape or weight_hidden.ndim != 2:
        raise ValueError("weight_hidden and weight_embed must have the same 2-D shape")
    if weight_hidden.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("weights must be bfloat16 or float32")
    if weight_embed.dtype != weight_hidden.dtype:
        raise ValueError("weights must have the same dtype")
    if weight_hidden.device != weight_embed.device:
        raise ValueError("weights must be on the same device")
    return weight_hidden.float() * weight_embed.float()
