# SPDX-License-Identifier: Apache-2.0
"""Paged MXFP4 index scores for Ascend 950 decode and verification."""

from functools import cache
from typing import NamedTuple

import torch

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_DENSE_META = "indexer.paged_mqa_logits_metadata"
_SPARSE_META = "indexer.paged_sparse_mqa_logits_metadata"
_DENSE = "indexer.paged_mqa_logits"
_SPARSE = "indexer.paged_sparse_mqa_logits"
_ARCH35 = {Generation.ARCH35}


@cache
def _deepgemm():
    try:
        import deep_gemm
    except (ImportError, OSError) as exc:
        raise ImportError("Paged MQA requires DeepGEMM-Ascend") from exc
    for name in (
        "get_paged_mqa_logits_metadata",
        "get_paged_sparse_mqa_logits_metadata",
        "fp8_fp4_paged_mqa_logits",
        "fp8_fp4_paged_sparse_mqa_logits",
    ):
        if not hasattr(deep_gemm, name):
            raise ImportError(f"Paged MQA requires DeepGEMM-Ascend with {name}")
    return deep_gemm


class _DenseMetadata(NamedTuple):
    lengths: torch.Tensor
    pages: torch.Tensor
    owners: torch.Tensor
    schedule: object


class _SparseMetadata(NamedTuple):
    schedule: object
    num_blocks: int
    block_size: int


def _check_rows(lengths, pages, owners):
    rows = lengths.numel()
    if (
        lengths.shape != (rows, 1)
        or owners.shape != (rows,)
        or pages.ndim != 2
        or pages.size(0) != rows
        or not pages.size(1)
    ):
        raise ValueError("expected lengths[R,1], pages[R,P] and owners[R]")
    for x in (lengths, pages, owners):
        if (
            x.dtype != torch.int32
            or x.device != lengths.device
            or not x.is_contiguous()
        ):
            raise ValueError("expected contiguous int32 row metadata on one device")


@register_impl(_DENSE_META, "auto", supported_generations=_ARCH35)
@register_impl(_DENSE_META, "deepgemm", supported_generations=_ARCH35)
def _dense_metadata(lengths, pages, owners, num_heads):
    schedule = _deepgemm().get_paged_mqa_logits_metadata(lengths, num_heads, owners)
    return _DenseMetadata(lengths, pages, owners, schedule)


@register_impl(_DENSE_META, "torch_native", supported_generations=_ARCH35)
def _dense_metadata_native(lengths, pages, owners, num_heads):
    return lengths, pages


@register_operator(_DENSE_META)
def paged_mqa_logits_metadata(lengths, pages, owners, num_heads, *, impl="auto"):
    """Prepare dense metadata from prepare_paged_mqa_rows outputs.

    Rows of each request must be consecutive. The opaque result can be
    shared by layers using the same row mapping and query head count.
    Use the same backend for metadata and scoring.
    """
    _check_rows(lengths, pages, owners)
    return get_impl_by_name(_DENSE_META, impl)(lengths, pages, owners, num_heads)


@register_impl(_SPARSE_META, "auto", supported_generations=_ARCH35)
@register_impl(_SPARSE_META, "deepgemm", supported_generations=_ARCH35)
def _sparse_metadata(lengths, pages, owners, page_size, blocks, block_size):
    schedule = _deepgemm().get_paged_sparse_mqa_logits_metadata(
        lengths.view(-1), pages, owners, page_size, blocks, torch.int8, block_size
    )
    return _SparseMetadata(schedule, blocks.size(1), block_size)


@register_impl(_SPARSE_META, "torch_native", supported_generations=_ARCH35)
def _sparse_metadata_native(lengths, pages, owners, page_size, blocks, block_size):
    return lengths, pages, blocks, block_size


@register_operator(_SPARSE_META)
def paged_sparse_mqa_logits_metadata(
    lengths, pages, owners, page_size, blocks, block_size, *, impl="auto"
):
    """Prepare a sparse schedule from the source rows and sorted block IDs.

    blocks[R,B] is the int32 output of prepare_mqa_candidate_blocks.
    DeepGEMM caches the gathered keys on first use. Rebuild the schedule
    whenever the rows, selected blocks or key cache contents change.
    """
    _check_rows(lengths, pages, owners)
    if (
        blocks.ndim != 2
        or blocks.size(0) != lengths.size(0)
        or not blocks.size(1)
        or blocks.device != lengths.device
        or blocks.dtype != torch.int32
        or not blocks.is_contiguous()
        or block_size not in (8, 16)
        or page_size <= 0
        or page_size % block_size
    ):
        raise ValueError(
            "expected contiguous int32 blocks[R,B] and block_size 8 or 16 dividing page_size"
        )
    return get_impl_by_name(_SPARSE_META, impl)(
        lengths, pages, owners, page_size, blocks, block_size
    )


def _deepgemm_views(q, scales, cache):
    rows, heads, width = q.shape
    if (
        width != 64
        or q.dtype != torch.uint8
        or scales.dtype != torch.uint8
        or scales.shape != (rows, heads, 2, 2)
        or cache.dtype != torch.uint8
        or cache.ndim != 2
        or cache.size(1) % 68
    ):
        raise ValueError(
            "expected packed uint8 q[R,H,64], scales[R,H,2,2] and cache[P,S*68]"
        )
    query = (
        q.view(torch.int8).unsqueeze(1),
        scales.view(rows, 1, heads, 4).view(torch.int16),
    )
    # The ABI uses a per-token byte count. Each physical page still stores
    # all key bytes followed by all scale bytes. Neither view copies data.
    return query, cache.view(cache.size(0), -1, 1, width + 4)


@register_impl(_DENSE, "auto", supported_generations=_ARCH35)
@register_impl(_DENSE, "deepgemm", supported_generations=_ARCH35)
def _dense(q, scales, weights, cache, metadata):
    query, kv = _deepgemm_views(q, scales, cache)
    return _deepgemm().fp8_fp4_paged_mqa_logits(
        query,
        kv,
        weights,
        metadata.lengths,
        metadata.pages,
        metadata.schedule,
        metadata.pages.size(1) * kv.size(1),
        indices=metadata.owners,
        use_ascend_kv_layout=False,
    )


@register_impl(_DENSE, "torch_native", supported_generations=_ARCH35)
@register_impl(_SPARSE, "torch_native", supported_generations=_ARCH35)
def _torch_native(q, scales, weights, cache, metadata):
    from ...implementation.torch_native.indexer.paged_mqa_logits import paged_mqa_logits

    return paged_mqa_logits(q, scales, weights, cache, *metadata)


@register_operator(_DENSE)
def paged_mqa_logits(q, scales, weights, cache, metadata, *, impl="auto"):
    """Score dense logical keys using paged_mqa_logits_metadata.

    Pass uint8 E2M1 Q [R,H,64], uint8 E8M0 scales [R,H,2,2], BF16
    weights [R,H] and uint8 cache [P,S*68]. Returns BF16 [R,L*S]
    for L page columns. Only the visible prefix of each row is defined.
    """
    return get_impl_by_name(_DENSE, impl)(q, scales, weights, cache, metadata)


@register_impl(_SPARSE, "auto", supported_generations=_ARCH35)
@register_impl(_SPARSE, "deepgemm", supported_generations=_ARCH35)
def _sparse(q, scales, weights, cache, metadata):
    query, kv = _deepgemm_views(q, scales, cache)
    return _deepgemm().fp8_fp4_paged_sparse_mqa_logits(
        query, kv, weights, metadata.schedule, metadata.num_blocks, metadata.block_size
    )


@register_operator(_SPARSE)
def paged_sparse_mqa_logits(q, scales, weights, cache, metadata, *, impl="auto"):
    """Score selected blocks using paged_sparse_mqa_logits_metadata.

    Uses the same inputs as paged_mqa_logits. Returns BF16 [R,B*block_size]
    in compact block order. Use the compact lengths for top-k, then map the
    resulting columns back to logical positions with restore_mqa_indices.
    """
    return get_impl_by_name(_SPARSE, impl)(q, scales, weights, cache, metadata)
