"""Public append_window_to_topk operator and implementation registration."""

import operator
from typing import Optional

import torch

from ..utils.registry import get_impl_by_name, register_impl, register_operator

_OP_NAME = "attention.append_window_to_topk"

_triton_fn = None
_torch_native_fn = None


@register_impl(_OP_NAME, "auto")
@register_impl(_OP_NAME, "triton")
def _triton_impl(*args, **kwargs):
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.attention.append_window_to_topk import (
            append_window_to_topk,
        )

        _triton_fn = append_window_to_topk
    return _triton_fn(*args, **kwargs)


@register_impl(_OP_NAME, "torch_native")
def _torch_native_impl(*args, **kwargs):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.attention.append_window_to_topk import (
            append_window_to_topk,
        )

        _torch_native_fn = append_window_to_topk
    return _torch_native_fn(*args, **kwargs)


def _positive_int(name, value):
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, not bool")
    try:
        value = operator.index(value)
    except TypeError as error:
        raise TypeError(f"{name} must be an integer") from error
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return value


def _require_int32(name, tensor):
    if tensor.dtype != torch.int32:
        raise TypeError(f"{name} must be int32, got {tensor.dtype}")


def _require_tensor(name, value):
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(value).__name__}")
    if value.layout != torch.strided:
        raise ValueError(f"{name} must have torch.strided layout, got {value.layout}")


def _require_contiguous_1d(name, tensor):
    if tensor.dim() != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {tensor.shape}")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")


def _validate(
    topk_slots,
    seq_lens,
    page_table,
    page_rows,
    ragged_offsets,
):
    """Check metadata-only constraints; never reads device values."""
    _require_tensor("topk_slots", topk_slots)
    _require_tensor("seq_lens", seq_lens)
    _require_tensor("page_table", page_table)
    if page_rows is not None:
        _require_tensor("page_rows", page_rows)
    if ragged_offsets is not None:
        _require_tensor("ragged_offsets", ragged_offsets)
    if topk_slots.dim() != 2:
        raise ValueError(
            f"topk_slots must be two-dimensional, got shape {topk_slots.shape}"
        )
    if page_table.dim() != 2:
        raise ValueError(
            f"page_table must be two-dimensional, got shape {page_table.shape}"
        )
    _require_int32("topk_slots", topk_slots)
    _require_int32("seq_lens", seq_lens)
    _require_int32("page_table", page_table)
    _require_contiguous_1d("seq_lens", seq_lens)
    if topk_slots.stride(1) != 1:
        raise ValueError("topk_slots must have an inner stride of 1")
    if page_table.stride(1) != 1:
        raise ValueError("page_table must have an inner stride of 1")

    device = topk_slots.device
    if device.type != "npu":
        raise ValueError(f"topk_slots must be on an NPU device, got {device}")
    for name, tensor in (
        ("seq_lens", seq_lens),
        ("page_table", page_table),
        ("page_rows", page_rows),
        ("ragged_offsets", ragged_offsets),
    ):
        if tensor is not None and tensor.device != device:
            raise ValueError(f"{name} must be on {device}, got {tensor.device}")

    num_rows = topk_slots.shape[0]
    live_rows = seq_lens.numel()
    if live_rows > num_rows:
        raise ValueError(
            f"seq_lens has {live_rows} live rows but topk_slots has {num_rows}"
        )

    if page_rows is not None:
        _require_int32("page_rows", page_rows)
        _require_contiguous_1d("page_rows", page_rows)
        if page_rows.numel() < live_rows:
            raise ValueError(
                f"page_rows has {page_rows.numel()} rows, need {live_rows}"
            )

    if ragged_offsets is not None:
        _require_int32("ragged_offsets", ragged_offsets)
        _require_contiguous_1d("ragged_offsets", ragged_offsets)
        if ragged_offsets.numel() < live_rows:
            raise ValueError(
                f"ragged_offsets has {ragged_offsets.numel()} rows, "
                f"need {live_rows}"
            )
    else:
        if live_rows and page_table.shape[1] == 0:
            raise ValueError(
                "page_table must have at least one page column (N_pages >= 1) "
                "for paged lookup"
            )
        if page_rows is not None:
            if live_rows and page_table.shape[0] == 0:
                raise ValueError("page_table has no rows for paged lookup")
        elif page_table.shape[0] < live_rows:
            raise ValueError(
                f"page_table has {page_table.shape[0]} rows for {live_rows} queries "
                "and no row map"
            )


@register_operator(_OP_NAME)
def append_window_to_topk(
    topk_slots: torch.Tensor,
    seq_lens: torch.Tensor,
    page_table: torch.Tensor,
    *,
    window: int,
    page_size: int,
    alignment: int,
    page_rows: Optional[torch.Tensor] = None,
    ragged_offsets: Optional[torch.Tensor] = None,
    impl: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Append the trailing sliding window to DSA top-k rows.

    All tensors are on the same NPU device and are not modified.
    ``topk_slots`` is int32 ``[T, K]`` with inner stride 1 (non-tight row
    strides are supported) holding physical KV slots for the historical top-k
    tokens, already mapped by the indexer. ``seq_lens`` is contiguous int32
    ``[M]`` with ``M <= T`` and the per-query visible length; negative lengths
    are treated as 0 and rows ``M..T-1`` are graph-padding rows that come out
    empty. ``page_table`` is int32 ``[B, N_pages]`` with inner stride 1
    (non-tight row strides are supported), with ``N_pages >= 1`` in paged mode
    when ``M > 0``; it is not read in ragged mode. The
    trailing ``window`` positions become physical slots through
    ``ragged_offsets[row]`` when given, otherwise through
    ``page_table[page_row, pos // page_size] * page_size + pos % page_size``.
    ``page_rows`` (default ``None``) is an optional contiguous int32 ``[>= M]``
    tensor mapping each query row to its page-table row and defaults to the
    query row itself. ``ragged_offsets`` (default ``None``) is an optional
    contiguous int32 ``[>= M]`` tensor giving each query's start offset in the
    flattened KV; when present it wins over ``page_rows`` and ``page_table``.
    ``window``, ``page_size`` and ``alignment`` are positive integers;
    ``alignment`` rounds the fixed output width up so graph capture sees a
    stable shape.

    The result is ``(slots, lengths)``: int32 ``[T, out_width]`` on the input
    device where each live row is ``[valid top-k | window slots | -1 padding]``,
    and int32 ``[T]`` with the number of valid indices per row. The whole output
    is rewritten on every call, so graph replay never leaks a previous call's
    indices. ``impl`` (default ``"auto"``) accepts ``"auto"``, ``"triton"``, or
    ``"torch_native"``; ``"auto"`` selects Triton.
    """

    window = _positive_int("window", window)
    page_size = _positive_int("page_size", page_size)
    alignment = _positive_int("alignment", alignment)
    _validate(topk_slots, seq_lens, page_table, page_rows, ragged_offsets)
    return get_impl_by_name(_OP_NAME, impl)(
        topk_slots,
        seq_lens,
        page_table,
        window=window,
        page_size=page_size,
        alignment=alignment,
        page_rows=page_rows,
        ragged_offsets=ragged_offsets,
    )
