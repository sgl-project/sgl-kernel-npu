"""Public fused full-row SwiGLU and per-token dynamic INT8 quantization."""

import torch

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_OP_NAME = "activation.fused_swiglu_dynamic_quant"
_MIN_HALF_WIDTH = 128
_MAX_HALF_WIDTH = 18432
_torch_native_fn = None


def _validate_inputs(x: torch.Tensor, require_npu: bool) -> None:
    if require_npu and x.device.type != "npu":
        raise ValueError(f"x must reside on an NPU device, got {x.device}")
    if x.requires_grad:
        raise ValueError("x must not require gradients")
    if x.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f"x must have dtype bfloat16 or float16, got {x.dtype}")
    if x.ndim < 2:
        raise ValueError(
            f"x must have at least 2 dimensions [..., 2 * C], got {x.ndim}D"
        )
    if not x.is_contiguous():
        raise ValueError("x must be contiguous")
    full_width = x.shape[-1]
    if full_width <= 0 or (full_width & 1) != 0:
        raise ValueError(
            f"last dimension of x must be positive and even, got {full_width}"
        )
    half_width = full_width // 2
    if (
        half_width < _MIN_HALF_WIDTH
        or half_width > _MAX_HALF_WIDTH
        or (half_width % _MIN_HALF_WIDTH) != 0
    ):
        raise ValueError(
            f"output hidden width C = x.shape[-1] // 2 must be a multiple of {_MIN_HALF_WIDTH} in [{_MIN_HALF_WIDTH}, {_MAX_HALF_WIDTH}], got {half_width}"
        )


@register_impl(_OP_NAME, "auto", supported_generations={Generation.ARCH22})
@register_impl(_OP_NAME, "ascendc", supported_generations={Generation.ARCH22})
def _ascendc_impl(x: torch.Tensor):
    _validate_inputs(x, require_npu=True)
    return torch.ops.npu.fused_swiglu_dynamic_quant(x)


@register_impl(_OP_NAME, "torch_native")
def _torch_native_impl(x: torch.Tensor):
    _validate_inputs(x, require_npu=False)
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.activation.fused_swiglu_dynamic_quant import (
            fused_swiglu_dynamic_quant,
        )

        _torch_native_fn = fused_swiglu_dynamic_quant
    return _torch_native_fn(x)


@register_operator(_OP_NAME)
def fused_swiglu_dynamic_quant(x: torch.Tensor, *, impl: str = "auto"):
    """Apply split-half SwiGLU (`silu(gate) * up`) and per-token dynamic INT8 quantization.

    ``auto`` selects the Ascend C implementation on ``arch22`` without automatic
    fallback. Each row's activated FP32 hidden vector stays UB-resident across
    input tiles and is quantized in a single full-row vector pass followed by one
    continuous-DMA INT8 store before W8A8 ``down_proj``.

    Args:
        x (torch.Tensor): Contiguous tensor of shape ``[..., 2 * C]`` with dtype
            ``torch.bfloat16`` or ``torch.float16``, where the first ``C`` columns
            hold ``gate`` and the second ``C`` columns hold ``up``, and ``C`` is a
            multiple of ``128`` in ``[128, 18432]``.
        impl (str): Keyword-only backend name: ``"auto"``, ``"ascendc"``, or
            ``"torch_native"``. Default: ``"auto"``.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: ``(y_q, y_scale)`` where ``y_q`` has shape
        ``[..., C]`` and dtype ``torch.int8``, and ``y_scale`` has shape ``[...]``
        and dtype ``torch.float32`` on ``x``'s device.
    """
    return get_impl_by_name(_OP_NAME, impl)(x)
