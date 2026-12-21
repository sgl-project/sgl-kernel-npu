"""Build compact virtual page tables for rescoring eight-key candidates."""

import torch

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_OP = "indexer.compact_indexer_pages"


@register_impl(_OP, "auto", supported_generations={Generation.ARCH22})
@register_impl(_OP, "triton", supported_generations={Generation.ARCH22})
def _triton_impl(*args):
    from ...implementation.triton.indexer.compact_indexer_pages import (
        compact_indexer_pages,
    )

    return compact_indexer_pages(*args)


@register_impl(_OP, "torch_native")
def _torch_native_impl(*args):
    from ...implementation.torch_native.indexer.compact_indexer_pages import (
        compact_indexer_pages,
    )

    return compact_indexer_pages(*args)


@register_operator(_OP)
def compact_indexer_pages(
    blocks,
    query_offsets,
    kv_lengths,
    block_table,
    num_key_pages,
    *,
    candidate_lengths=None,
    impl="auto",
):
    """Build one right-aligned, causal candidate table per query.

    The input pool has 64 keys per page. Virtual pages contain eight keys,
    each repeated twice. Retain the first occurrence of each valid block,
    placing complete blocks before the causal tail. Ignore padded queries.

    Args:
        blocks: Int32 [rows, 1, 2048] logical block IDs, padded with -1.
        query_offsets: Int32 [requests + 1] nondecreasing query boundaries
            beginning at zero. The final offset excludes trailing padding.
        kv_lengths: Int32 [requests] final lengths in logical key units.
        block_table: Int32 [requests, pages] with unit inner stride.
        num_key_pages: Number of physical 64-key pages in the pool.
        candidate_lengths: Optional int32 [rows, 1] valid prefix sizes.
            Omit for a producer that reserves but does not fill lengths.
        impl: "auto" and "triton" require arch22, like the LI V2 candidate
            producer. "torch_native" selects the tensor reference.

    Returns:
        Int32 logical blocks and virtual page IDs [rows, 2048], both zero
        padded, then valid and launch lengths [rows] in duplicated key units.
        Only the launch length is clamped to at least one.
    """
    if blocks.ndim != 3 or blocks.shape[1:] != (1, 2048):
        raise ValueError("blocks must have shape [rows, 1, 2048]")
    requests = kv_lengths.numel()
    if kv_lengths.ndim != 1 or not 1 <= requests <= 64:
        raise ValueError("kv_lengths must be a vector of length 1 to 64")
    if query_offsets.shape != (requests + 1,):
        raise ValueError("query_offsets must contain one boundary per request plus one")
    if (
        block_table.ndim != 2
        or block_table.shape[0] != requests
        or not 1 <= block_table.shape[1] <= 2048
        or block_table.stride(1) != 1
    ):
        raise ValueError("block_table must have 1 to 2048 columns with unit stride")
    if type(num_key_pages) is not int or not 1 <= num_key_pages <= 4096:
        raise ValueError("num_key_pages must be an integer in [1, 4096]")
    if candidate_lengths is not None and candidate_lengths.shape != (
        blocks.shape[0],
        1,
    ):
        raise ValueError("candidate_lengths must have shape [rows, 1]")
    for tensor in (blocks, query_offsets, kv_lengths, block_table, candidate_lengths):
        if tensor is None:
            continue
        if tensor.dtype != torch.int32:
            raise TypeError("all input tensors must be int32")
        if tensor.device != blocks.device:
            raise ValueError("all inputs must be on the same device")
        if tensor is not block_table and not tensor.is_contiguous():
            raise ValueError("inputs other than block_table must be contiguous")
    return get_impl_by_name(_OP, impl)(
        blocks, query_offsets, kv_lengths, block_table, num_key_pages, candidate_lengths
    )
