# SPDX-License-Identifier: Apache-2.0
"""Paged MXFP4 index scores for Ascend 950 decode and verification."""

from typing import NamedTuple

import torch

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator
from ._mqa import check_packed_query

_DENSE_META = "indexer.paged_mqa_logits_metadata"
_SPARSE_META = "indexer.paged_sparse_mqa_logits_metadata"
_DENSE = "indexer.paged_mqa_logits"
_SPARSE = "indexer.paged_sparse_mqa_logits"
_ARCH35 = {Generation.ARCH35}

_dense_metadata_fn = None
_dense_metadata_native_fn = None
_sparse_metadata_fn = None
_sparse_metadata_native_fn = None
_dense_fn = None
_torch_native_fn = None
_sparse_fn = None


class _DenseMetadata(NamedTuple):
    lengths: torch.Tensor
    pages: torch.Tensor
    owners: torch.Tensor
    schedule: object


class _SparseMetadata(NamedTuple):
    schedule: object
    num_blocks: int
    block_size: int


@register_impl(_DENSE_META, "auto", supported_generations=_ARCH35)
@register_impl(_DENSE_META, "deepgemm", supported_generations=_ARCH35)
def _dense_metadata(lengths, pages, owners, num_heads):
    global _dense_metadata_fn
    if _dense_metadata_fn is None:
        from deep_gemm import get_paged_mqa_logits_metadata

        _dense_metadata_fn = get_paged_mqa_logits_metadata
    schedule = _dense_metadata_fn(lengths, num_heads, owners)
    return _DenseMetadata(lengths, pages, owners, schedule)


@register_impl(_DENSE_META, "torch_native", supported_generations=_ARCH35)
def _dense_metadata_native(*args):
    global _dense_metadata_native_fn
    if _dense_metadata_native_fn is None:
        from ...implementation.torch_native.indexer.paged_mqa_logits import (
            paged_mqa_logits_metadata,
        )

        _dense_metadata_native_fn = paged_mqa_logits_metadata
    return _dense_metadata_native_fn(*args)


@register_operator(_DENSE_META)
def paged_mqa_logits_metadata(lengths, pages, owners, num_heads, *, impl="auto"):
    """Prepare dense metadata from prepare_paged_mqa_rows outputs.

    Rows of each request must be consecutive. The opaque result can be
    shared by layers using the same row mapping and query head count.
    Use the same backend for metadata and scoring.
    """
    if owners.device != lengths.device or pages.device != lengths.device:
        raise ValueError("lengths, pages and owners must be on the same device")
    if pages.ndim != 2 or not pages.size(1):
        raise ValueError("expected pages[R,P] with P > 0")
    return get_impl_by_name(_DENSE_META, impl)(lengths, pages, owners, num_heads)


@register_impl(_SPARSE_META, "auto", supported_generations=_ARCH35)
@register_impl(_SPARSE_META, "deepgemm", supported_generations=_ARCH35)
def _sparse_metadata(lengths, pages, owners, page_size, blocks, block_size):
    global _sparse_metadata_fn
    if _sparse_metadata_fn is None:
        from deep_gemm import get_paged_sparse_mqa_logits_metadata

        _sparse_metadata_fn = get_paged_sparse_mqa_logits_metadata
    schedule = _sparse_metadata_fn(
        lengths.squeeze(1), pages, owners, page_size, blocks, torch.int8, block_size
    )
    return _SparseMetadata(schedule, blocks.size(1), block_size)


@register_impl(_SPARSE_META, "torch_native", supported_generations=_ARCH35)
def _sparse_metadata_native(*args):
    global _sparse_metadata_native_fn
    if _sparse_metadata_native_fn is None:
        from ...implementation.torch_native.indexer.paged_mqa_logits import (
            paged_sparse_mqa_logits_metadata,
        )

        _sparse_metadata_native_fn = paged_sparse_mqa_logits_metadata
    return _sparse_metadata_native_fn(*args)


@register_operator(_SPARSE_META)
def paged_sparse_mqa_logits_metadata(
    lengths, pages, owners, page_size, blocks, block_size, *, impl="auto"
):
    """Prepare a sparse schedule from the source rows and sorted block IDs.

    blocks[R,B] is the int32 output of prepare_mqa_candidate_blocks.
    B * block_size must be page-aligned and at most 16384 tokens.
    DeepGEMM caches the gathered keys on first use. Rebuild the schedule
    whenever the rows, selected blocks or key cache contents change.
    """
    if page_size not in (64, 128) or block_size not in (8, 16):
        raise ValueError("expected page_size 64 or 128 and block_size 8 or 16")
    if blocks.ndim != 2 or not blocks.size(1):
        raise ValueError("expected blocks[R,B] with B > 0")
    capacity = blocks.size(1)
    if capacity % (page_size // block_size) or capacity * block_size > 16384:
        raise ValueError(
            "paged sparse capacity must cover whole pages and at most 16384 tokens"
        )
    return get_impl_by_name(_SPARSE_META, impl)(
        lengths, pages, owners, page_size, blocks, block_size
    )


def _deepgemm_views(q, scales, cache):
    rows, heads, width = q.shape
    query = (
        q.view(torch.int8).unsqueeze(1),
        scales.view(rows, 1, heads, 4).view(torch.int16),
    )
    # The ABI uses a per-token byte count. Each physical page still stores
    # all key bytes followed by all scale bytes. Neither view copies data.
    num_pages, _ = cache.shape
    return query, cache.view(num_pages, -1, 1, width + 4)


@register_impl(_DENSE, "auto", supported_generations=_ARCH35)
@register_impl(_DENSE, "deepgemm", supported_generations=_ARCH35)
def _dense(q, scales, weights, cache, metadata):
    global _dense_fn
    if _dense_fn is None:
        from deep_gemm import fp8_fp4_paged_mqa_logits

        _dense_fn = fp8_fp4_paged_mqa_logits
    query, kv = _deepgemm_views(q, scales, cache)
    return _dense_fn(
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
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.indexer.paged_mqa_logits import (
            paged_mqa_logits,
        )

        _torch_native_fn = paged_mqa_logits
    return _torch_native_fn(q, scales, weights, cache, *metadata)


@register_operator(_DENSE)
def paged_mqa_logits(q, scales, weights, cache, metadata, *, impl="auto"):
    """Score dense logical keys using paged_mqa_logits_metadata.

    Pass uint8 E2M1 Q [R,H,64], uint8 E8M0 scales [R,H,2,2], BF16
    weights [R,H] and uint8 cache [P,S*68]. Returns BF16 [R,L*S]
    for L page columns. Only the visible prefix of each row is defined.
    """
    check_packed_query(q, scales)
    return get_impl_by_name(_DENSE, impl)(q, scales, weights, cache, metadata)


@register_impl(_SPARSE, "auto", supported_generations=_ARCH35)
@register_impl(_SPARSE, "deepgemm", supported_generations=_ARCH35)
def _sparse(q, scales, weights, cache, metadata):
    global _sparse_fn
    if _sparse_fn is None:
        from deep_gemm import fp8_fp4_paged_sparse_mqa_logits

        _sparse_fn = fp8_fp4_paged_sparse_mqa_logits
    query, kv = _deepgemm_views(q, scales, cache)
    return _sparse_fn(
        query, kv, weights, metadata.schedule, metadata.num_blocks, metadata.block_size
    )


@register_operator(_SPARSE)
def paged_sparse_mqa_logits(q, scales, weights, cache, metadata, *, impl="auto"):
    """Score selected blocks using paged_sparse_mqa_logits_metadata.

    Uses the same inputs as paged_mqa_logits. Returns BF16 [R,B*block_size]
    in compact block order. Use the compact lengths for top-k, then map the
    resulting columns back to logical positions with restore_mqa_indices.
    """
    check_packed_query(q, scales)
    return get_impl_by_name(_SPARSE, impl)(q, scales, weights, cache, metadata)
