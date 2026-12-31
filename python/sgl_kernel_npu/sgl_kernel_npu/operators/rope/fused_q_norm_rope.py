"""Public fused per-head Q RMSNorm + partial interleaved RoPE operator."""

import math
import numbers
from typing import Optional

import torch

from ..utils.registry import get_impl_by_name, register_impl, register_operator

_OP_NAME = "rope.fused_q_norm_rope"
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)
# The Triton kernel loads the nope and rope-tail slices of a head row as
# separate contiguous FP32 blocks; capping head_dim bounds those live blocks
# within the unified-buffer budget.
_MAX_HEAD_DIM = 2048

_triton_fn = None
_torch_native_fn = None


@register_impl(_OP_NAME, "auto")
@register_impl(_OP_NAME, "triton")
def _triton_impl(q_input, q_output, eps, freqs_cis, positions):
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.rope.fused_q_norm_rope import fused_q_norm_rope

        _triton_fn = fused_q_norm_rope
    return _triton_fn(q_input, q_output, eps, freqs_cis, positions)


@register_impl(_OP_NAME, "torch_native")
def _torch_native_impl(q_input, q_output, eps, freqs_cis, positions):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.rope.fused_q_norm_rope import (
            fused_q_norm_rope,
        )

        _torch_native_fn = fused_q_norm_rope
    return _torch_native_fn(q_input, q_output, eps, freqs_cis, positions)


def _require_tensor(name, value):
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(value).__name__}")
    if value.layout != torch.strided:
        raise ValueError(f"{name} must have torch.strided layout, got {value.layout}")


def _storage_span(tensor: torch.Tensor):
    if tensor.numel() == 0:
        return None
    elem = tensor.element_size()
    base_ptr = tensor.untyped_storage().data_ptr()
    start = base_ptr + tensor.storage_offset() * elem
    max_offset = 0
    for size, stride in zip(tensor.shape, tensor.stride()):
        if size > 1:
            max_offset += (size - 1) * abs(stride)
    return base_ptr, start, start + (max_offset + 1) * elem


def _tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.device != b.device:
        return False
    span_a = _storage_span(a)
    span_b = _storage_span(b)
    if span_a is None or span_b is None:
        return False
    ptr_a, start_a, end_a = span_a
    ptr_b, start_b, end_b = span_b
    return ptr_a == ptr_b and start_a < end_b and start_b < end_a


def _validate_inputs(q_input, q_output, eps, freqs_cis, positions):
    _require_tensor("q_input", q_input)
    _require_tensor("q_output", q_output)
    _require_tensor("freqs_cis", freqs_cis)
    _require_tensor("positions", positions)

    if q_input.ndim != 3:
        raise ValueError(
            f"q_input must be 3D [B, H, head_dim], got shape {tuple(q_input.shape)}."
        )
    if q_output.ndim != 3:
        raise ValueError(
            f"q_output must be 3D [B, H, head_dim], got shape {tuple(q_output.shape)}."
        )
    if freqs_cis.ndim != 2:
        raise ValueError(
            "freqs_cis must be 2D ([max_pos, rope_dim // 2] for complex64 or "
            f"[max_pos, rope_dim] for float32), got shape {tuple(freqs_cis.shape)}."
        )
    if positions.ndim != 1:
        raise ValueError(
            f"positions must be 1D [B], got shape {tuple(positions.shape)}."
        )

    if q_input.dtype not in _SUPPORTED_DTYPES:
        raise ValueError(
            f"q_input must have bfloat16 or float16 dtype, got {q_input.dtype}."
        )
    if q_output.dtype != q_input.dtype:
        raise ValueError(
            f"q_output dtype must match q_input ({q_input.dtype}), "
            f"got {q_output.dtype}."
        )
    if q_output.shape != q_input.shape:
        raise ValueError(
            f"q_output shape must match q_input {tuple(q_input.shape)}, "
            f"got {tuple(q_output.shape)}."
        )

    batch, num_heads, head_dim = q_input.shape
    if head_dim < 2:
        raise ValueError(f"head_dim must be at least 2, got {head_dim}.")
    if head_dim > _MAX_HEAD_DIM:
        raise ValueError(f"head_dim must be at most {_MAX_HEAD_DIM}, got {head_dim}.")
    if q_input.stride(-1) != 1:
        raise ValueError(
            f"q_input must have unit last stride, got strides {q_input.stride()}."
        )
    if q_input.stride(-2) != head_dim:
        raise ValueError(
            f"q_input must have head stride equal to head_dim ({head_dim}), "
            f"got stride {q_input.stride(-2)}."
        )
    if not q_output.is_contiguous():
        raise ValueError(
            f"q_output must be contiguous, got strides {q_output.stride()}."
        )

    for name, value in (
        ("q_output", q_output),
        ("freqs_cis", freqs_cis),
        ("positions", positions),
    ):
        if value.device != q_input.device:
            raise ValueError(
                f"{name} must be on the same device as q_input ({q_input.device}), "
                f"got {value.device}."
            )

    if freqs_cis.dtype == torch.complex64:
        rope_dim = 2 * freqs_cis.shape[-1]
    elif freqs_cis.dtype == torch.float32:
        rope_dim = freqs_cis.shape[-1]
    else:
        raise ValueError(
            f"freqs_cis must have complex64 or float32 dtype, got {freqs_cis.dtype}."
        )
    if not freqs_cis.is_contiguous():
        raise ValueError(
            f"freqs_cis must be contiguous, got strides {freqs_cis.stride()}."
        )
    if freqs_cis.shape[0] < 1:
        raise ValueError(
            f"freqs_cis must have at least one position row, "
            f"got shape {tuple(freqs_cis.shape)}."
        )
    if rope_dim % 2 != 0:
        raise ValueError(f"rope_dim must be even, got {rope_dim}.")
    if not 2 <= rope_dim <= head_dim:
        raise ValueError(
            f"rope_dim must satisfy 2 <= rope_dim <= head_dim ({head_dim}), "
            f"got {rope_dim}."
        )

    if positions.dtype not in (torch.int32, torch.int64):
        raise ValueError(
            f"positions must have int32 or int64 dtype, got {positions.dtype}."
        )
    if positions.shape[0] != batch:
        raise ValueError(
            f"positions length must equal batch size {batch}, "
            f"got {positions.shape[0]}."
        )

    if eps is not None:
        if isinstance(eps, bool) or not isinstance(eps, numbers.Real):
            raise TypeError(
                f"eps must be a finite positive real number or None, got {eps!r}."
            )
        eps_value = float(eps)
        if not math.isfinite(eps_value) or eps_value <= 0.0:
            raise ValueError(f"eps must be finite and positive, got {eps!r}.")

    if _tensors_overlap(q_output, q_input):
        raise ValueError("q_output must not alias q_input.")
    if _tensors_overlap(q_output, freqs_cis):
        raise ValueError("q_output must not alias freqs_cis.")


@register_operator(_OP_NAME)
def fused_q_norm_rope(
    q_input: torch.Tensor,
    q_output: torch.Tensor,
    eps: Optional[float],
    freqs_cis: torch.Tensor,
    positions: torch.Tensor,
    *,
    impl: str = "auto",
) -> torch.Tensor:
    """Fuse weightless per-head RMSNorm and partial interleaved RoPE on Q.

    Args:
        q_input (torch.Tensor): BF16/FP16 ``[B, H, D]`` tensor with
            ``2 <= D <= 2048``, unit last stride, and head stride ``D``; batch
            stride may exceed ``H * D`` (e.g. a slice of merged ``[q_up | gate]``).
        q_output (torch.Tensor): Contiguous BF16/FP16 ``[B, H, D]`` buffer on
            the same device as ``q_input``; must not alias ``q_input`` or
            ``freqs_cis``. Written in place and returned.
        eps (float | None): Finite positive RMS epsilon for weightless per-head
            RMSNorm (``rsqrt(mean(x^2) + eps)`` in FP32, rounded to input dtype
            before RoPE), or ``None`` to skip normalization.
        freqs_cis (torch.Tensor): Contiguous ``complex64 [max_pos, R // 2]`` or
            contiguous ``float32 [max_pos, R]`` interleaved ``(cos, sin)`` table
            on ``q_input.device`` with ``max_pos >= 1`` and even ``2 <= R <= D``.
        positions (torch.Tensor): 1D ``int32`` or ``int64`` ``[B]`` tensor on
            ``q_input.device`` indexing rows of ``freqs_cis``.
        impl (str): Keyword-only backend name, default ``"auto"``: accepts
            ``"auto"``, ``"triton"``, or ``"torch_native"``. ``"auto"`` selects
            Triton (requires NPU tensors; ``"torch_native"`` also supports CPU).

    Returns:
        torch.Tensor: ``q_output`` containing the fused result (returned
        unchanged without launching a kernel when ``B == 0`` or ``H == 0``).
    """
    _validate_inputs(q_input, q_output, eps, freqs_cis, positions)
    return get_impl_by_name(_OP_NAME, impl)(
        q_input,
        q_output,
        None if eps is None else float(eps),
        freqs_cis,
        positions,
    )
