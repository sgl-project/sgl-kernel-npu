"""Public fused Engram gate-forward operator."""

import math

import torch

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator
from ..utils.tilelang_utils import tilelang_arch35_api_ready

_tilelang_fn = None
_torch_native_fn = None


@register_impl(
    "engram.engram_gate_fwd", "tilelang", supported_generations={Generation.ARCH35}
)
def _tilelang_impl(
    hidden_states,
    kv,
    weight_xk_fused,
    weight_value,
    eps,
    clamp_value,
    *,
    save_for_backward=True,
    image_token_mask=None,
    inplace=False,
):
    global _tilelang_fn
    if _tilelang_fn is None:
        from ...implementation.tilelang.engram.engram_gate_fwd import engram_gate_fwd

        _tilelang_fn = engram_gate_fwd
    return _tilelang_fn(
        hidden_states,
        kv,
        weight_xk_fused,
        weight_value,
        eps,
        clamp_value,
        save_for_backward=save_for_backward,
        image_token_mask=image_token_mask,
        inplace=inplace,
    )


@register_impl(
    "engram.engram_gate_fwd",
    "torch_native",
    supported_generations={Generation.ARCH22, Generation.ARCH35},
)
def _torch_native_impl(
    hidden_states,
    kv,
    weight_xk_fused,
    weight_value,
    eps,
    clamp_value,
    *,
    save_for_backward=True,
    image_token_mask=None,
    inplace=False,
):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.engram.engram_gate_fwd import (
            engram_gate_fwd,
        )

        _torch_native_fn = engram_gate_fwd
    return _torch_native_fn(
        hidden_states,
        kv,
        weight_xk_fused,
        weight_value,
        eps,
        clamp_value,
        save_for_backward=save_for_backward,
        image_token_mask=image_token_mask,
        inplace=inplace,
    )


@register_impl(
    "engram.engram_gate_fwd",
    "auto",
    supported_generations={Generation.ARCH35},
)
def _auto_arch35(
    hidden_states,
    kv,
    weight_xk_fused,
    weight_value,
    eps,
    clamp_value,
    *,
    save_for_backward=True,
    image_token_mask=None,
    inplace=False,
):
    if tilelang_arch35_api_ready():
        from ...implementation.tilelang.engram.engram_gate_fwd import (
            can_run_engram_gate_fwd,
        )

        if can_run_engram_gate_fwd(
            hidden_states,
            kv,
            weight_xk_fused,
            weight_value,
            image_token_mask,
            save_for_backward,
            inplace,
        ):
            return _tilelang_impl(
                hidden_states,
                kv,
                weight_xk_fused,
                weight_value,
                eps,
                clamp_value,
                save_for_backward=save_for_backward,
                image_token_mask=image_token_mask,
                inplace=inplace,
            )
    return _torch_native_impl(
        hidden_states,
        kv,
        weight_xk_fused,
        weight_value,
        eps,
        clamp_value,
        save_for_backward=save_for_backward,
        image_token_mask=image_token_mask,
        inplace=inplace,
    )


@register_impl(
    "engram.engram_gate_fwd",
    "auto",
    supported_generations={Generation.ARCH22},
)
def _auto_arch22(
    hidden_states,
    kv,
    weight_xk_fused,
    weight_value,
    eps,
    clamp_value,
    *,
    save_for_backward=True,
    image_token_mask=None,
    inplace=False,
):
    return _torch_native_impl(
        hidden_states,
        kv,
        weight_xk_fused,
        weight_value,
        eps,
        clamp_value,
        save_for_backward=save_for_backward,
        image_token_mask=image_token_mask,
        inplace=inplace,
    )


@register_operator("engram.engram_gate_fwd")
def engram_gate_fwd(
    hidden_states,
    kv,
    weight_xk_fused,
    weight_value,
    eps,
    clamp_value,
    *,
    save_for_backward=True,
    image_token_mask=None,
    inplace=False,
    impl="auto",
):
    """Fused Engram gate forward with per-copy RMSNorm and signed-sqrt sigmoid.

    Args:
        hidden_states: NPU tensor [T, 4, D], BF16 or FP32.
        kv: NPU tensor [T, 5, D], BF16, one key per copy then shared value.
        weight_xk_fused: NPU FP32 tensor [4, D], the pre-fused gate weight.
        weight_value: Optional NPU [D] tensor, BF16 or FP32, for value RMSNorm.
        eps: Positive RMSNorm epsilon.
        clamp_value: Nonnegative clamp before signed square root.
        save_for_backward: Return ``(output, dot, gate_score, rstd_x, rstd_kv)``.
        image_token_mask: Optional bool [T] mask; matching rows keep hidden_states.
        inplace: Write the result into hidden_states. Not valid with save_for_backward.
        impl: ``"auto"``, ``"tilelang"``, or ``"torch_native"``.
    """
    if not (
        isinstance(hidden_states, torch.Tensor)
        and isinstance(kv, torch.Tensor)
        and isinstance(weight_xk_fused, torch.Tensor)
    ):
        raise TypeError("hidden_states, kv, and weight_xk_fused must be tensors")
    if hidden_states.device.type != "npu":
        raise ValueError("hidden_states must be an NPU tensor")
    if hidden_states.ndim != 3 or hidden_states.shape[1] != 4:
        raise ValueError("hidden_states must have shape [T, 4, D]")
    if hidden_states.shape[2] <= 0:
        raise ValueError("hidden_states hidden_size must be positive")
    if hidden_states.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("hidden_states must be bfloat16 or float32")
    if kv.dtype != torch.bfloat16:
        raise ValueError("kv must be bfloat16")
    if weight_xk_fused.dtype != torch.float32:
        raise ValueError("weight_xk_fused must be float32")
    if kv.shape != (hidden_states.shape[0], 5, hidden_states.shape[2]):
        raise ValueError("kv must have shape [T, 5, D]")
    if weight_xk_fused.shape != (4, hidden_states.shape[2]):
        raise ValueError("weight_xk_fused must have shape [4, D]")
    if weight_value is not None:
        if not isinstance(weight_value, torch.Tensor):
            raise TypeError("weight_value must be a tensor or None")
        if weight_value.shape != (hidden_states.shape[2],):
            raise ValueError("weight_value must have shape [D]")
        if weight_value.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError("weight_value must be bfloat16 or float32")
    if image_token_mask is not None:
        if not isinstance(image_token_mask, torch.Tensor):
            raise TypeError("image_token_mask must be a tensor or None")
        if image_token_mask.shape != (hidden_states.shape[0],):
            raise ValueError("image_token_mask must have shape [T]")
        if image_token_mask.dtype != torch.bool:
            raise ValueError("image_token_mask must be a bool tensor")
    if type(eps) not in (int, float) or not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be positive and finite")
    if (
        type(clamp_value) not in (int, float)
        or not math.isfinite(clamp_value)
        or clamp_value < 0
    ):
        raise ValueError("clamp_value must be nonnegative and finite")
    if save_for_backward and inplace:
        raise ValueError("save_for_backward and inplace cannot both be true")
    for tensor in (
        hidden_states,
        kv,
        weight_xk_fused,
        weight_value,
        image_token_mask,
    ):
        if tensor is not None and (
            not tensor.is_contiguous() or tensor.device != hidden_states.device
        ):
            raise ValueError("all tensors must be contiguous and share a device")
    if torch.is_grad_enabled() and (
        hidden_states.requires_grad
        or kv.requires_grad
        or weight_xk_fused.requires_grad
        or (weight_value is not None and weight_value.requires_grad)
    ):
        raise ValueError("engram_gate_fwd is inference only")
    return get_impl_by_name("engram.engram_gate_fwd", impl)(
        hidden_states,
        kv,
        weight_xk_fused,
        weight_value,
        float(eps),
        float(clamp_value),
        save_for_backward=save_for_backward,
        image_token_mask=image_token_mask,
        inplace=inplace,
    )
