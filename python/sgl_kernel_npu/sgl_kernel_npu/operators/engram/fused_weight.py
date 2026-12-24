"""Public fused Engram gate-weight operator."""

import torch

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator
from ..utils.tilelang_utils import tilelang_arch35_api_ready

_tilelang_fn = None
_torch_native_fn = None


@register_impl(
    "engram.fused_weight", "tilelang", supported_generations={Generation.ARCH35}
)
def _tilelang_impl(weight_hidden, weight_embed):
    global _tilelang_fn
    if _tilelang_fn is None:
        from ...implementation.tilelang.engram.fused_weight import fused_weight

        _tilelang_fn = fused_weight
    return _tilelang_fn(weight_hidden, weight_embed)


@register_impl(
    "engram.fused_weight",
    "torch_native",
    supported_generations={Generation.ARCH22, Generation.ARCH35},
)
def _torch_native_impl(weight_hidden, weight_embed):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.engram.fused_weight import fused_weight

        _torch_native_fn = fused_weight
    return _torch_native_fn(weight_hidden, weight_embed)


@register_impl(
    "engram.fused_weight",
    "auto",
    supported_generations={Generation.ARCH35},
)
def _auto_arch35(weight_hidden, weight_embed):
    if weight_hidden.dtype == torch.bfloat16 and tilelang_arch35_api_ready():
        from ...implementation.tilelang.engram.fused_weight import can_run_fused_weight

        if can_run_fused_weight(weight_hidden, weight_embed):
            return _tilelang_impl(weight_hidden, weight_embed)
    return _torch_native_impl(weight_hidden, weight_embed)


@register_impl(
    "engram.fused_weight",
    "auto",
    supported_generations={Generation.ARCH22},
)
def _auto_arch22(weight_hidden, weight_embed):
    return _torch_native_impl(weight_hidden, weight_embed)


@register_operator("engram.fused_weight")
def fused_weight(weight_hidden, weight_embed, *, impl="auto"):
    """Compute the FP32 product ``weight_hidden * weight_embed``.

    ``auto`` uses TileLang-Ascend on arch35 when available and otherwise
    selects ``torch_native``. Explicit ``tilelang`` requires the arch35
    TileLang-Ascend toolchain.

    Args:
        weight_hidden: Contiguous NPU tensor [hc_mult, hidden_size], BF16 or FP32.
        weight_embed: Same shape, dtype, and device as ``weight_hidden``.
        impl: ``"auto"``, ``"tilelang"``, or ``"torch_native"``.
    """
    if not isinstance(weight_hidden, torch.Tensor) or not isinstance(
        weight_embed, torch.Tensor
    ):
        raise TypeError("weight_hidden and weight_embed must be tensors")
    if weight_hidden.shape != weight_embed.shape or weight_hidden.ndim != 2:
        raise ValueError("weight_hidden and weight_embed must have the same 2-D shape")
    if weight_hidden.device != weight_embed.device:
        raise ValueError("weight_hidden and weight_embed must share a device")
    if weight_hidden.device.type != "npu":
        raise ValueError("weight_hidden and weight_embed must be NPU tensors")
    if weight_hidden.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("weights must be bfloat16 or float32")
    if weight_embed.dtype != weight_hidden.dtype:
        raise ValueError("weights must have the same dtype")
    if not weight_hidden.is_contiguous() or not weight_embed.is_contiguous():
        raise ValueError("weight_hidden and weight_embed must be contiguous")
    if torch.is_grad_enabled() and (
        weight_hidden.requires_grad or weight_embed.requires_grad
    ):
        raise ValueError("fused_weight is inference only")
    return get_impl_by_name("engram.fused_weight", impl)(weight_hidden, weight_embed)
