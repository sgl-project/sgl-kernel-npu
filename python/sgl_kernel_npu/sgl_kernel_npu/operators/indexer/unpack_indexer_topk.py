"""Recover logical Top-K IDs from unordered scores for duplicated keys."""

import torch

from ..utils.registry import get_impl_by_name, register_impl, register_operator

_OP = "indexer.unpack_indexer_topk"


@register_impl(_OP, "auto")
@register_impl(_OP, "triton")
def _triton_impl(*args):
    from ...implementation.triton.indexer.unpack_indexer_topk import unpack_indexer_topk

    return unpack_indexer_topk(*args)


@register_impl(_OP, "torch_native")
def _torch_native_impl(*args):
    from ...implementation.torch_native.indexer.unpack_indexer_topk import (
        unpack_indexer_topk,
    )

    return unpack_indexer_topk(*args)


@register_operator(_OP)
def unpack_indexer_topk(selected, scores, logical, used, *, impl="auto"):
    """Return up to 512 distinct logical token IDs in descending score order.

    Each virtual key has two adjacent copies. Either copy can be missing at
    a tie boundary, and input slot order need not match score order. Scores
    for valid slots must be finite. Ties have no specified order.

    Args:
        selected: Int32 [rows, 1, 1024] offsets in duplicated key rows.
        scores: FP32 [rows, 1, 1024] corresponding scores.
        logical: Int32 [rows, 2048] unique logical blocks from compact_indexer_pages.
        used: Int32 [rows] valid duplicated row counts, not launch lengths.
        impl: "auto" (Triton), "triton" or "torch_native".

    Returns:
        Int32 [rows, 512] logical IDs with -1 padding. Inputs must be
        contiguous on one device. No duplicate-key pool is allocated.
    """
    if selected.ndim != 3 or selected.shape[1:] != (1, 1024):
        raise ValueError("selected must have shape [rows, 1, 1024]")
    rows = selected.shape[0]
    for name, tensor, shape, dtype in (
        ("selected", selected, selected.shape, torch.int32),
        ("scores", scores, selected.shape, torch.float32),
        ("logical", logical, (rows, 2048), torch.int32),
        ("used", used, (rows,), torch.int32),
    ):
        if tensor.shape != shape or not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous with shape {shape}")
        if tensor.dtype != dtype:
            raise TypeError(f"{name} must have dtype {dtype}")
        if tensor.device != selected.device:
            raise ValueError(f"{name} must be on the same device as selected")
    return get_impl_by_name(_OP, impl)(selected, scores.detach(), logical, used)
