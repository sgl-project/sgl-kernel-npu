"""Restore fixed LongCat attention windows after BF16 history retrieval."""

import torch

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_OP = "indexer.longcat_restore_windows"


@register_impl(_OP, "auto", supported_generations={Generation.ARCH35})
@register_impl(_OP, "ascendc", supported_generations={Generation.ARCH35})
def _ascendc_impl(indices, scores, visible):
    return torch.ops.npu.longcat_restore_windows(indices, scores, visible)


@register_impl(_OP, "torch_native")
def _native_impl(indices, scores, visible):
    from ...implementation.torch_native.indexer.longcat_restore_windows import (
        longcat_restore_windows,
    )

    return longcat_restore_windows(indices, scores, visible)


@register_operator(_OP)
def longcat_restore_windows(indices, scores, visible, *, impl="auto"):
    """Combine 16 initial positions, 1024 recent ones and up to 1008 history picks.

    Inputs are contiguous int32 indices and FP32 scores [rows, 1, 1024]
    from LightningIndexerV2 and int32 visible lengths [rows]. Return int32
    logical token positions [rows, 2048] padded with -1.
    """
    if (
        indices.ndim != 3
        or indices.shape[1:] != (1, 1024)
        or scores.shape != indices.shape
    ):
        raise ValueError("indices and scores must have shape [rows, 1, 1024]")
    if visible.shape != (indices.size(0),):
        raise ValueError("visible must have shape [rows]")
    if (
        indices.dtype != torch.int32
        or visible.dtype != torch.int32
        or scores.dtype != torch.float32
    ):
        raise TypeError("expected int32 indices, float32 scores and int32 visible")
    if not all(
        t.device == indices.device and t.is_contiguous()
        for t in (indices, scores, visible)
    ):
        raise ValueError("inputs must be contiguous on the same device")
    return get_impl_by_name(_OP, impl)(indices, scores, visible)
