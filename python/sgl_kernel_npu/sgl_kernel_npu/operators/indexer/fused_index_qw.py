"""Interleaved RoPE, MXFP4 Index-Q packing and head-weight scaling."""

import math

import torch

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator
from ..utils.tilelang_utils import tilelang_arch35_api_ready

_OP = "indexer.fused_index_qw"

_tilelang_fn = None
_torch_native_fn = None


@register_impl(_OP, "auto", supported_generations={Generation.ARCH35})
def _auto(*args):
    if not tilelang_arch35_api_ready():
        raise RuntimeError(
            "fused_index_qw requires TileLang-Ascend with SimdVF on arch35"
        )
    return _tilelang(*args)


@register_impl(_OP, "tilelang", supported_generations={Generation.ARCH35})
def _tilelang(*args):
    global _tilelang_fn
    if _tilelang_fn is None:
        from ...implementation.tilelang.indexer.fused_index_qw import fused_index_qw

        _tilelang_fn = fused_index_qw
    return _tilelang_fn(*args)


@register_impl(_OP, "torch_native", supported_generations={Generation.ARCH35})
def _torch_native(*args):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.indexer.fused_index_qw import fused_index_qw

        _torch_native_fn = fused_index_qw
    return _torch_native_fn(*args)


@register_operator(_OP)
def fused_index_qw(q, cos, sin, w, weight_scale, *, native_weights=False, impl="auto"):
    """Pack BF16 Index Q [T,32,128] and scale BF16 weights [T,32] on Ascend 950.

    Interleaved BF16 cos/sin [T,64] repeat each angle twice. Only Q may have
    gaps between token rows. Returns packed E2M1 [T,32,64], E8M0 [T,32,2,2]
    (both uint8) and scaled weights [T,32] in FP32 or BF16 (native_weights).
    The default backend requires TileLang-Ascend. Explicit torch_native is
    a CPU reference and is not suitable for graph capture.
    """
    if (
        q.device.type != "npu"
        or q.ndim != 3
        or q.shape[1:] != (32, 128)
        or q.dtype != torch.bfloat16
        or q.stride()[1:] != (128, 1)
        or q.stride(0) < 32 * 128
    ):
        raise ValueError(
            "q must be BF16 [T,32,128] on NPU with packed heads and nonoverlapping rows"
        )
    for x, width in ((cos, 64), (sin, 64), (w, 32)):
        if (
            x.device != q.device
            or x.dtype != torch.bfloat16
            or x.shape != (q.shape[0], width)
            or not x.is_contiguous()
        ):
            raise ValueError(
                "expected contiguous BF16 cos/sin [T,64] and w [T,32] on q.device"
            )
    if not isinstance(weight_scale, (float, int)) or not math.isfinite(weight_scale):
        raise ValueError("weight_scale must be a finite scalar")
    if not isinstance(native_weights, bool):
        raise ValueError("native_weights must be a bool")
    return get_impl_by_name(_OP, impl)(
        q, cos, sin, w, float(weight_scale), native_weights
    )
