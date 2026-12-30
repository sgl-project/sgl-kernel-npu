"""Public fused GDN per-head gated RMSNorm and per-row dynamic INT8 quantization."""

import math

import torch

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_OP_NAME = "norm.fused_gdn_rmsnorm_gated_quant"
_SUPPORTED_ACTIVATIONS = ("swish", "silu", "sigmoid")
_HEAD_DIM = 128
_MAX_HEADS = 48
_torch_native_fn = None


def _validate_inputs(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    activation: str,
    in_scale: float,
    require_npu_layout: bool,
) -> bool:
    if activation not in _SUPPORTED_ACTIVATIONS:
        raise ValueError(
            f"Unsupported gate activation {activation!r}; expected one of {_SUPPORTED_ACTIVATIONS}"
        )
    if x.device != z.device or x.device != weight.device:
        raise ValueError("x, z, and weight must reside on the same device")
    if require_npu_layout and x.device.type != "npu":
        raise ValueError(f"x must reside on an NPU device, got {x.device}")
    if x.requires_grad or z.requires_grad or weight.requires_grad:
        raise ValueError("inputs must not require gradients")
    if x.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f"x must have dtype bfloat16 or float16, got {x.dtype}")
    if z.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f"z must have dtype bfloat16 or float16, got {z.dtype}")
    if weight.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError(
            f"weight must have dtype bfloat16, float16, or float32, got {weight.dtype}"
        )
    if x.ndim != 3 or z.ndim != 3 or x.shape != z.shape:
        raise ValueError(
            f"x and z must be matching 3D tensors [rows, num_heads, 128], got {tuple(x.shape)} vs {tuple(z.shape)}"
        )
    rows, num_heads, head_dim = x.shape
    if head_dim != _HEAD_DIM:
        raise ValueError(f"head_dim must be {_HEAD_DIM}, got {head_dim}")
    if num_heads < 2 or num_heads > _MAX_HEADS or (num_heads & 1) != 0:
        raise ValueError(
            f"num_heads must be an even integer in [2, {_MAX_HEADS}], got {num_heads}"
        )
    if weight.ndim != 1 or weight.shape[0] != _HEAD_DIM or not weight.is_contiguous():
        raise ValueError(
            f"weight must be a contiguous 1D tensor of shape [{_HEAD_DIM}]"
        )
    eps_f = float(eps)
    in_scale_f = float(in_scale)
    if not math.isfinite(eps_f) or eps_f < 0.0:
        raise ValueError(f"eps must be finite and non-negative, got {eps}")
    if not math.isfinite(in_scale_f):
        raise ValueError(f"in_scale must be finite, got {in_scale}")

    if require_npu_layout:
        width = num_heads * head_dim
        if x.stride(1) != head_dim or x.stride(2) != 1:
            raise ValueError(
                "x must be contiguous within each [num_heads, head_dim] row"
            )
        if z.stride(1) != head_dim or z.stride(2) != 1:
            raise ValueError(
                "z must be contiguous within each [num_heads, head_dim] row"
            )
        if rows > 1:
            if x.stride(0) < width or (x.stride(0) & 15) != 0:
                raise ValueError(
                    f"x.stride(0) must be >= {width} and divisible by 16, got {x.stride(0)}"
                )
            if z.stride(0) < width or (z.stride(0) & 15) != 0:
                raise ValueError(
                    f"z.stride(0) must be >= {width} and divisible by 16, got {z.stride(0)}"
                )
    return activation == "sigmoid"


@register_impl(_OP_NAME, "auto", supported_generations={Generation.ARCH22})
@register_impl(_OP_NAME, "ascendc", supported_generations={Generation.ARCH22})
def _ascendc_impl(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    activation: str = "swish",
    in_scale: float = 1.0,
):
    is_sigmoid = _validate_inputs(
        x, z, weight, eps, activation, in_scale, require_npu_layout=True
    )
    return torch.ops.npu.fused_gdn_rmsnorm_gated_quant(
        x, z, weight, float(eps), is_sigmoid, float(in_scale)
    )


@register_impl(_OP_NAME, "torch_native")
def _torch_native_impl(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    activation: str = "swish",
    in_scale: float = 1.0,
):
    _validate_inputs(x, z, weight, eps, activation, in_scale, require_npu_layout=False)
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.norm.fused_gdn_rmsnorm_gated_quant import (
            fused_gdn_rmsnorm_gated_quant,
        )

        _torch_native_fn = fused_gdn_rmsnorm_gated_quant
    return _torch_native_fn(
        x, z, weight, eps=eps, activation=activation, in_scale=in_scale
    )


@register_operator(_OP_NAME)
def fused_gdn_rmsnorm_gated_quant(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    activation: str = "swish",
    in_scale: float = 1.0,
    *,
    impl: str = "auto",
):
    """Apply per-head gated RMSNorm (`D=128`) and per-row dynamic INT8 quantization.

    ``auto`` selects the Ascend C implementation on ``arch22`` without automatic
    fallback. Each head is normalized in FP32, scaled by ``weight``, multiplied by
    ``silu(z)`` (for ``"swish"``/``"silu"``) or ``sigmoid(z)`` (for ``"sigmoid"``),
    and dynamically quantized per flattened row ``[num_heads * 128]`` to symmetric
    INT8 in ``[-127, 127]`` with an FP32 row scale floored at ``1e-12``.

    Args:
        x (torch.Tensor): Input tensor of shape ``[rows, num_heads, 128]`` with dtype
            ``torch.bfloat16`` or ``torch.float16``. Row-strided views with
            16-element-aligned ``stride(0)`` and contiguous trailing ``[num_heads, 128]``
            slices are supported on ``ascendc``.
        z (torch.Tensor): Gate tensor matching ``x``'s shape and device, with dtype
            ``torch.bfloat16`` or ``torch.float16``. Row-strided views with
            16-element-aligned ``stride(0)`` are supported without copying.
        weight (torch.Tensor): Contiguous 1D RMSNorm weight of shape ``[128]`` on
            ``x``'s device with dtype ``torch.bfloat16``, ``torch.float16``, or
            ``torch.float32``.
        eps (float): Non-negative epsilon added inside ``rsqrt``. Default: ``1e-6``.
        activation (str): Gate activation, ``"swish"``, ``"silu"``, or ``"sigmoid"``.
            Default: ``"swish"``.
        in_scale (float): Optional scalar factor multiplied into ``x`` before RMSNorm.
            Default: ``1.0``.
        impl (str): Keyword-only backend name: ``"auto"``, ``"ascendc"``, or
            ``"torch_native"``. Default: ``"auto"``.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: ``(y_q, y_scale)`` where ``y_q`` has shape
        ``[rows, num_heads * 128]`` and dtype ``torch.int8``, and ``y_scale`` has
        shape ``[rows]`` and dtype ``torch.float32`` on ``x``'s device.
    """
    return get_impl_by_name(_OP_NAME, impl)(
        x, z, weight, eps=eps, activation=activation, in_scale=in_scale
    )
