"""Public fused attention sigmoid gate and per-row dynamic INT8 quantization."""

import torch

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_OP_NAME = "activation.fused_attn_gate_dynamic_quant"
_MAX_WIDTH = 8192
_MAX_DMA_STRIDE_BLOCKS = 65535
_torch_native_fn = None


def _validate_inputs(
    attn_out: torch.Tensor, gate: torch.Tensor, require_npu_layout: bool
) -> None:
    if attn_out.device != gate.device:
        raise ValueError("attn_out and gate must reside on the same device")
    if require_npu_layout and attn_out.device.type != "npu":
        raise ValueError(
            f"attn_out must reside on an NPU device, got {attn_out.device}"
        )
    if attn_out.requires_grad or gate.requires_grad:
        raise ValueError("inputs must not require gradients")
    if attn_out.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(
            f"attn_out must have dtype bfloat16 or float16, got {attn_out.dtype}"
        )
    if gate.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f"gate must have dtype bfloat16 or float16, got {gate.dtype}")
    if attn_out.ndim not in (2, 3) or gate.ndim not in (2, 3):
        raise ValueError(
            f"attn_out and gate must be 2D or 3D tensors, got {attn_out.ndim}D and {gate.ndim}D"
        )
    if not attn_out.is_contiguous():
        raise ValueError("attn_out must be contiguous")

    rows = attn_out.shape[0]
    if gate.shape[0] != rows:
        raise ValueError(
            f"attn_out and gate must share leading row count, got {rows} vs {gate.shape[0]}"
        )
    width = (
        attn_out.shape[1]
        if attn_out.ndim == 2
        else attn_out.shape[1] * attn_out.shape[2]
    )
    if width <= 0 or width > _MAX_WIDTH or (width & 31) != 0:
        raise ValueError(
            f"flattened row width must be a positive multiple of 32 up to {_MAX_WIDTH}, got {width}"
        )
    gate_width = gate.shape[1] if gate.ndim == 2 else gate.shape[1] * gate.shape[2]
    if gate_width != width:
        raise ValueError(
            f"gate flattened width {gate_width} must match attn_out width {width}"
        )
    if attn_out.ndim == 3 and gate.ndim == 3 and attn_out.shape != gate.shape:
        raise ValueError(
            f"3D attn_out and 3D gate shapes must match, got {tuple(attn_out.shape)} vs {tuple(gate.shape)}"
        )

    if require_npu_layout:
        if gate.ndim == 2:
            if gate.stride(1) != 1:
                raise ValueError(
                    f"2D gate must have unit stride on dim 1, got {gate.stride(1)}"
                )
            if rows > 1 and (gate.stride(0) < width or (gate.stride(0) & 15) != 0):
                raise ValueError(
                    f"2D gate.stride(0) must be >= {width} and divisible by 16, got {gate.stride(0)}"
                )
        else:
            num_heads, head_dim = gate.shape[1], gate.shape[2]
            if (head_dim & 15) != 0:
                raise ValueError(
                    f"3D gate head_dim must be divisible by 16, got {head_dim}"
                )
            if gate.stride(2) != 1:
                raise ValueError(
                    f"3D gate must have unit stride on dim 2, got {gate.stride(2)}"
                )
            head_stride = head_dim if num_heads <= 1 else gate.stride(1)
            if (
                head_stride < head_dim
                or (head_stride & 15) != 0
                or ((head_stride - head_dim) >> 4) > _MAX_DMA_STRIDE_BLOCKS
            ):
                raise ValueError(
                    f"3D gate.stride(1) must be >= {head_dim}, divisible by 16, and fit 16-bit DMA block stride, got {gate.stride(1)}"
                )
            intra_span = (num_heads - 1) * head_stride + head_dim
            if rows > 1 and (gate.stride(0) < intra_span or (gate.stride(0) & 15) != 0):
                raise ValueError(
                    f"3D gate.stride(0) must be >= {intra_span} and divisible by 16, got {gate.stride(0)}"
                )


@register_impl(_OP_NAME, "auto", supported_generations={Generation.ARCH22})
@register_impl(_OP_NAME, "ascendc", supported_generations={Generation.ARCH22})
def _ascendc_impl(attn_out: torch.Tensor, gate: torch.Tensor):
    _validate_inputs(attn_out, gate, require_npu_layout=True)
    return torch.ops.npu.fused_attn_gate_dynamic_quant(attn_out, gate)


@register_impl(_OP_NAME, "torch_native")
def _torch_native_impl(attn_out: torch.Tensor, gate: torch.Tensor):
    _validate_inputs(attn_out, gate, require_npu_layout=False)
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.activation.fused_attn_gate_dynamic_quant import (
            fused_attn_gate_dynamic_quant,
        )

        _torch_native_fn = fused_attn_gate_dynamic_quant
    return _torch_native_fn(attn_out, gate)


@register_operator(_OP_NAME)
def fused_attn_gate_dynamic_quant(
    attn_out: torch.Tensor, gate: torch.Tensor, *, impl: str = "auto"
):
    """Compute ``attn_out * sigmoid(gate)`` and quantize each row to dynamic INT8.

    ``auto`` selects the Ascend C implementation on ``arch22`` without automatic
    fallback. ``gate`` may be either a 2D view ``[rows, width]`` or a zero-copy
    strided 3D slice ``[rows, num_heads, head_dim]`` (such as per-head interleaved
    query-gate projections before ``o_proj``), avoiding an intermediate ``.reshape()``
    or ``.contiguous()`` copy before W8A8 output projection.

    Args:
        attn_out (torch.Tensor): Contiguous tensor of shape ``[rows, width]`` or
            ``[rows, num_heads, head_dim]`` with dtype ``torch.bfloat16`` or
            ``torch.float16``, where ``width`` is a multiple of 32 up to ``8192``.
        gate (torch.Tensor): Gate logits tensor on ``attn_out``'s device with dtype
            ``torch.bfloat16`` or ``torch.float16`` and matching flattened row width.
            Supports 2D ``[rows, width]`` and strided 3D ``[rows, num_heads, head_dim]``
            views with unit innermost stride and 16-element-aligned outer strides.
        impl (str): Keyword-only backend name: ``"auto"``, ``"ascendc"``, or
            ``"torch_native"``. Default: ``"auto"``.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: ``(y_q, y_scale)`` where ``y_q`` has shape
        ``[rows, width]`` and dtype ``torch.int8``, and ``y_scale`` has shape
        ``[rows]`` and dtype ``torch.float32`` on ``attn_out``'s device.
    """
    return get_impl_by_name(_OP_NAME, impl)(attn_out, gate)
