"""Merge routed experts into a shared expert output with staged BF16 rounding."""

import math
from functools import lru_cache

import torch

from ..utils.registry import get_impl_by_name, register_impl, register_operator

_OP = "moe.merge_routed_experts_"
_triton_fn = None
_torch_native_fn = None


@register_impl(_OP, "auto")
@register_impl(_OP, "triton")
def _triton_impl(shared, routed, scale):
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.moe.merge_routed_experts import (
            merge_routed_experts_,
        )

        _triton_fn = merge_routed_experts_
    return _triton_fn(shared, routed, scale)


@register_impl(_OP, "torch_native")
def _torch_native_impl(shared, routed, scale):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.moe.merge_routed_experts import (
            merge_routed_experts_,
        )

        _torch_native_fn = merge_routed_experts_
    return _torch_native_fn(shared, routed, scale)


@lru_cache(maxsize=64)
def _round_scale(scale):
    """Round host scalars once, outside the device graph and without a device read."""
    return torch.tensor(scale, device="cpu", dtype=torch.bfloat16).item()


@register_operator(_OP)
def merge_routed_experts_(shared, routed, scale, *, impl="auto"):
    """Apply an outstanding routed scale and update the shared output in place.

    Args:
        shared (torch.Tensor): Writable contiguous BF16 [tokens, hidden]
            with fewer than 2**31 elements.
        routed (torch.Tensor): Non-overlapping contiguous BF16 matrix matching
            shared on the same device. Must not already include the scale.
        scale (float): Finite routed scaling factor in BF16 range.
        impl (str): "auto" (Triton), "triton" or "torch_native".

    Returns:
        None. The scale, product and sum each round to BF16 in that order.
        In particular this is not an FP32 fused multiply-add.
    """
    if shared.ndim != 2 or shared.shape != routed.shape:
        raise ValueError("shared and routed must have matching matrix shapes")
    if shared.dtype != torch.bfloat16 or routed.dtype != torch.bfloat16:
        raise TypeError("shared and routed must be bfloat16")
    if shared.device != routed.device or not (
        shared.is_contiguous() and routed.is_contiguous()
    ):
        raise ValueError("inputs must be contiguous on the same device")
    if shared.requires_grad or routed.requires_grad:
        raise ValueError("merge_routed_experts_ is inference only")
    if shared.numel() >= 2**31:
        raise ValueError("expert outputs must fit int32 indexing")
    if abs(shared.data_ptr() - routed.data_ptr()) < shared.nbytes:
        raise ValueError("shared and routed must not overlap")
    if (
        type(scale) not in (int, float)
        or not math.isfinite(scale)
        or abs(scale) > torch.finfo(torch.bfloat16).max
    ):
        raise ValueError("scale must be finite and in bfloat16 range")
    factor = _round_scale(float(scale)) if scale else float(scale)
    return get_impl_by_name(_OP, impl)(shared, routed, factor)
