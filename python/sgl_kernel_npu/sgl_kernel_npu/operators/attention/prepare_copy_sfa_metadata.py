"""Public metadata preparation operator."""

import torch

from ..utils.registry import get_impl_by_name, register_impl, register_operator

_triton_fn = None
_torch_native_fn = None


@register_impl("attention.prepare_copy_sfa_metadata", "auto")
@register_impl("attention.prepare_copy_sfa_metadata", "triton")
def _triton_impl(**kwargs):
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.attention.prepare_copy_sfa_metadata import (
            prepare_copy_sfa_metadata,
        )

        _triton_fn = prepare_copy_sfa_metadata
    return _triton_fn(**kwargs)


@register_impl("attention.prepare_copy_sfa_metadata", "torch_native")
def _torch_native_impl(**kwargs):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.attention.prepare_copy_sfa_metadata import (
            prepare_copy_sfa_metadata,
        )

        _torch_native_fn = prepare_copy_sfa_metadata
    return _torch_native_fn(**kwargs)


@register_operator("attention.prepare_copy_sfa_metadata")
def prepare_copy_sfa_metadata(
    *,
    source_ids: torch.Tensor,
    valid_rows: torch.Tensor,
    sparse_rows: torch.Tensor,
    request_slots: torch.Tensor,
    seq_lens: torch.Tensor,
    actual_seq_lengths_kv: torch.Tensor,
    hbm_block_table: torch.Tensor,
    capacity: int,
    query_width: int = 1,
    impl="auto",
) -> None:
    """Prepare Copy-SFA metadata in place; auto selects Triton.

    source_ids is int32 [B * query_width, K]; invalid rows are set to -1.
    valid_rows and sparse_rows are bool [B] flags; request_slots and seq_lens
    are int32 [B] inputs. actual_seq_lengths_kv is an int32 [B] output and
    hbm_block_table is an int32 [B, H] output. capacity is the cache size,
    query_width is the number of queries per row, and impl selects auto,
    triton or torch_native. Returns None.
    """
    if query_width <= 0:
        raise ValueError("query_width must be positive")
    if source_ids.ndim != 2 or hbm_block_table.ndim != 2:
        raise ValueError("source_ids and hbm_block_table must be two-dimensional")
    batch, hbm_pages = hbm_block_table.shape
    rows, topk = source_ids.shape
    if batch <= 0 or rows != batch * query_width:
        raise ValueError("source_ids must have batch * query_width rows with batch > 0")
    if hbm_pages <= 0 or topk < hbm_pages or topk & (topk - 1):
        raise ValueError(
            "source_ids width must be a power of two >= the positive HBM page count"
        )
    for name, tensor, dtype, shape in (
        ("source_ids", source_ids, torch.int32, (rows, topk)),
        ("valid_rows", valid_rows, torch.bool, (batch,)),
        ("sparse_rows", sparse_rows, torch.bool, (batch,)),
        ("request_slots", request_slots, torch.int32, (batch,)),
        ("seq_lens", seq_lens, torch.int32, (batch,)),
        ("actual_seq_lengths_kv", actual_seq_lengths_kv, torch.int32, (batch,)),
        ("hbm_block_table", hbm_block_table, torch.int32, (batch, hbm_pages)),
    ):
        if tensor.shape != shape or tensor.dtype != dtype:
            raise ValueError(f"{name} must have shape {shape} and dtype {dtype}")
        if not tensor.is_contiguous() or tensor.device != source_ids.device:
            raise ValueError(f"{name} must be contiguous and on the source_ids device")
    return get_impl_by_name("attention.prepare_copy_sfa_metadata", impl)(
        source_ids=source_ids,
        valid_rows=valid_rows,
        sparse_rows=sparse_rows,
        request_slots=request_slots,
        seq_lens=seq_lens,
        actual_seq_lengths_kv=actual_seq_lengths_kv,
        hbm_block_table=hbm_block_table,
        capacity=capacity,
        query_width=query_width,
    )
