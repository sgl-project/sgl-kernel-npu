"""Public interface for fill_window_and_cmp_lengths."""

import torch

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_triton_fn = None
_torch_native_fn = None


@register_impl(
    "indexer.fill_window_and_cmp_lengths",
    "auto",
    supported_generations={Generation.ARCH35},
)
@register_impl(
    "indexer.fill_window_and_cmp_lengths",
    "triton",
    supported_generations={Generation.ARCH35},
)
def _triton_impl(*args, **kwargs):
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.indexer.fill_window_and_cmp_lengths import (
            fill_window_and_cmp_lengths,
        )

        _triton_fn = fill_window_and_cmp_lengths
    return _triton_fn(*args, **kwargs)


@register_impl(
    "indexer.fill_window_and_cmp_lengths",
    "torch_native",
    supported_generations={Generation.ARCH35},
)
def _torch_native_impl(*args, **kwargs):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.indexer.fill_window_and_cmp_lengths import (
            fill_window_and_cmp_lengths,
        )

        _torch_native_fn = fill_window_and_cmp_lengths
    return _torch_native_fn(*args, **kwargs)


@register_operator("indexer.fill_window_and_cmp_lengths")
def fill_window_and_cmp_lengths(
    *,
    positions,
    win_indices,
    win_lengths,
    index_topk,
    live_mask=None,
    floor=None,
    cmp_c1=None,
    cmp_c2=None,
    emit_unclamped=False,
    impl="auto"
):
    """Fill DeepSeek V4.1 prefill metadata in place on Ascend 950.

    Args:
        positions: Int32 or int64 [T] zero-based positions. Negative means empty.
        win_indices: Contiguous int32 [T, 1, W], 1 <= W <= 1024, padded with -1.
        win_lengths: Contiguous int32 [T, 1] window lengths.
        index_topk: Nonnegative upper bound for compressed lengths.
        live_mask: Optional bool [T]. Inactive rows have zero lengths.
        floor: Optional integer [T] minimum window starts.
        cmp_c1: Optional contiguous int32 [T, 1] output for ratio 1.
        cmp_c2: Optional contiguous int32 [T, 1] output for ratio 2.
        emit_unclamped: Also return lengths before masking and capping.
        impl: "auto" selects Triton. Use "torch_native" for comparison.

    Returns:
        Dictionary of requested raw int32 [T] lengths by ratio, empty by default.
    """
    if not isinstance(emit_unclamped, bool):
        raise TypeError("emit_unclamped must be bool")
    if positions.ndim != 1 or positions.dtype not in (torch.int32, torch.int64):
        raise ValueError("positions must be int32 or int64 [T]")
    rows = positions.numel()
    if (
        win_indices.ndim != 3
        or win_indices.shape[:2] != (rows, 1)
        or not 1 <= win_indices.shape[2] <= 1024
    ):
        raise ValueError("win_indices must have shape [T, 1, W] with 1 <= W <= 1024")
    if type(index_topk) is not int or not 0 <= index_topk <= 2147483647:
        raise ValueError("index_topk must be a nonnegative int32")
    if live_mask is not None and (
        live_mask.shape != positions.shape
        or live_mask.dtype != torch.bool
        or live_mask.device != positions.device
    ):
        raise ValueError("live_mask must be bool [T] on the positions device")
    if floor is not None and (
        floor.shape != positions.shape
        or floor.dtype not in (torch.int32, torch.int64)
        or floor.device != positions.device
    ):
        raise ValueError("floor must be int32 or int64 [T] on the positions device")
    if win_lengths.shape != (rows, 1) or any(
        x is not None and x.shape != (rows, 1) for x in (cmp_c1, cmp_c2)
    ):
        raise ValueError("length outputs must have shape [T, 1]")
    for buf in (win_indices, win_lengths, cmp_c1, cmp_c2):
        if buf is not None and (
            buf.device != positions.device
            or buf.dtype != torch.int32
            or not buf.is_contiguous()
        ):
            raise ValueError(
                "outputs must be contiguous int32 tensors on the positions device"
            )
    return get_impl_by_name("indexer.fill_window_and_cmp_lengths", impl)(
        positions=positions,
        win_indices=win_indices,
        win_lengths=win_lengths,
        index_topk=index_topk,
        live_mask=live_mask,
        floor=floor,
        cmp_c1=cmp_c1,
        cmp_c2=cmp_c2,
        emit_unclamped=emit_unclamped,
    )
