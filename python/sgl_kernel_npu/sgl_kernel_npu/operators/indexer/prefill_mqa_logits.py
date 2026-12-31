# SPDX-License-Identifier: Apache-2.0
"""Token-major MXFP4 index scores for Ascend 950 prefill."""

from typing import NamedTuple

import torch

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator
from ._mqa import check_packed_query

_GATHER = "indexer.gather_mqa_pages"
_DENSE = "indexer.prefill_mqa_logits"
_SPARSE_META = "indexer.prefill_sparse_mqa_logits_metadata"
_SPARSE = "indexer.prefill_sparse_mqa_logits"
_ARCH35 = {Generation.ARCH35}

_gather_fn = None
_gather_native_fn = None
_dense_fn = None
_dense_native_fn = None
_metadata_fn = None
_metadata_native_fn = None
_sparse_fn = None
_sparse_native_fn = None


@register_impl(_GATHER, "auto", supported_generations=_ARCH35)
@register_impl(_GATHER, "triton", supported_generations=_ARCH35)
def _gather(cache, pages):
    global _gather_fn
    if _gather_fn is None:
        from ...implementation.triton.indexer.gather_mqa_pages import gather_mqa_pages

        _gather_fn = gather_mqa_pages
    return _gather_fn(cache, pages)


@register_impl(_GATHER, "torch_native", supported_generations=_ARCH35)
def _gather_native(cache, pages):
    global _gather_native_fn
    if _gather_native_fn is None:
        from ...implementation.torch_native.indexer.gather_mqa_pages import (
            gather_mqa_pages,
        )

        _gather_native_fn = gather_mqa_pages
    return _gather_native_fn(cache, pages)


@register_operator(_GATHER)
def gather_mqa_pages(cache, pages, *, impl="auto"):
    """Gather physical pages in request order from uint8 cache[P,S*68].

    Each page stores S keys followed by S scale vectors. Returns contiguous
    uint8 keys[N,64] and scales[N,4] including the unused tails of live pages.
    """
    if (
        cache.dtype != torch.uint8
        or cache.ndim != 2
        or cache.size(1) not in (64 * 68, 128 * 68)
        or not cache.is_contiguous()
        or pages.ndim != 1
        or pages.dtype not in (torch.int32, torch.int64)
        or pages.device != cache.device
        or not pages.is_contiguous()
    ):
        raise ValueError("expected packed MXFP4 pages and a contiguous page ID vector")
    return get_impl_by_name(_GATHER, impl)(cache, pages)


def _check_inputs(q, scales, kv):
    check_packed_query(q, scales)
    keys, key_scales = kv
    if (
        keys.ndim != 2
        or keys.size(1) != 64
        or keys.dtype != torch.uint8
        or key_scales.dtype != torch.uint8
        or key_scales.shape != (keys.size(0), 4)
    ):
        raise ValueError("expected packed uint8 keys[N,64] and key_scales[N,4]")


def _views(q, scales, kv):
    keys, key_scales = kv
    query = (q.view(torch.int8), scales.view(*q.shape[:2], 4).view(torch.int16))
    return query, (keys.view(torch.int8), key_scales.view(torch.int16))


@register_impl(_DENSE, "auto", supported_generations=_ARCH35)
@register_impl(_DENSE, "deepgemm", supported_generations=_ARCH35)
def _dense(q, scales, weights, kv, starts, ends, width):
    global _dense_fn
    if _dense_fn is None:
        from deep_gemm import fp8_fp4_mqa_logits

        _dense_fn = fp8_fp4_mqa_logits
    query, keys = _views(q, scales, kv)
    return _dense_fn(query, keys, weights, starts, ends, width)


@register_impl(_DENSE, "torch_native", supported_generations=_ARCH35)
def _dense_native(*args):
    global _dense_native_fn
    if _dense_native_fn is None:
        from ...implementation.torch_native.indexer.prefill_mqa_logits import (
            prefill_mqa_logits,
        )

        _dense_native_fn = prefill_mqa_logits
    return _dense_native_fn(*args)


@register_operator(_DENSE)
def prefill_mqa_logits(q, scales, weights, kv, starts, ends, width, *, impl="auto"):
    """Score [starts[r], ends[r]) in gathered KV into BF16 [R,width].

    Q and scales are packed uint8 [R,H,64] and [R,H,2,2]. Head weights
    are BF16 [R,H]. Bounds are contiguous int32 [R]. Column zero is the
    first visible key of the request, regardless of its offset in KV.
    """
    _check_inputs(q, scales, kv)
    return get_impl_by_name(_DENSE, impl)(q, scales, weights, kv, starts, ends, width)


class _SparseMetadata(NamedTuple):
    schedule: torch.Tensor
    capacity: int
    block_size: int


@register_impl(_SPARSE_META, "auto", supported_generations=_ARCH35)
@register_impl(_SPARSE_META, "deepgemm", supported_generations=_ARCH35)
def _metadata(starts, ends, num_keys, blocks, block_size):
    global _metadata_fn
    if _metadata_fn is None:
        from deep_gemm import get_sparse_mqa_logits_metadata

        _metadata_fn = get_sparse_mqa_logits_metadata
    schedule = _metadata_fn(starts, ends, num_keys, blocks, torch.int8, block_size)
    return _SparseMetadata(schedule, blocks.size(1), block_size)


@register_impl(_SPARSE_META, "torch_native", supported_generations=_ARCH35)
def _metadata_native(*args):
    global _metadata_native_fn
    if _metadata_native_fn is None:
        from ...implementation.torch_native.indexer.prefill_mqa_logits import (
            prefill_sparse_mqa_logits_metadata,
        )

        _metadata_native_fn = prefill_sparse_mqa_logits_metadata
    return _metadata_native_fn(*args)


@register_operator(_SPARSE_META)
def prefill_sparse_mqa_logits_metadata(
    starts, ends, num_keys, blocks, block_size, *, impl="auto"
):
    """Prepare a schedule shared by sparse layers scoring the same rows.

    blocks[R,B] holds sorted absolute block IDs in the concatenated KV.
    B must be in [1,4096] with B * block_size < 65536.
    The first min(B, ceil((end-start)/block_size)) entries must be unique
    and visible. The remaining entries are padding.
    """
    if block_size not in (8, 16) or blocks.ndim != 2 or not 1 <= blocks.size(1) <= 4096:
        raise ValueError(
            "expected blocks[R,B] with 1 <= B <= 4096 and block_size 8 or 16"
        )
    # DeepGEMM stores token offsets in 16 bits.
    if blocks.size(1) * block_size >= 65536:
        raise ValueError("prefill sparse capacity must be less than 65536 tokens")
    return get_impl_by_name(_SPARSE_META, impl)(
        starts, ends, num_keys, blocks, block_size
    )


@register_impl(_SPARSE, "auto", supported_generations=_ARCH35)
@register_impl(_SPARSE, "deepgemm", supported_generations=_ARCH35)
def _sparse(q, scales, weights, kv, metadata):
    global _sparse_fn
    if _sparse_fn is None:
        from deep_gemm import fp8_fp4_sparse_mqa_logits

        _sparse_fn = fp8_fp4_sparse_mqa_logits
    query, keys = _views(q, scales, kv)
    return _sparse_fn(
        query, keys, weights, metadata.schedule, metadata.capacity, metadata.block_size
    )


@register_impl(_SPARSE, "torch_native", supported_generations=_ARCH35)
def _sparse_native(*args):
    global _sparse_native_fn
    if _sparse_native_fn is None:
        from ...implementation.torch_native.indexer.prefill_mqa_logits import (
            prefill_sparse_mqa_logits,
        )

        _sparse_native_fn = prefill_sparse_mqa_logits
    return _sparse_native_fn(*args)


@register_operator(_SPARSE)
def prefill_sparse_mqa_logits(q, scales, weights, kv, metadata, *, impl="auto"):
    """Return BF16 logits in compact candidate order for each query."""
    _check_inputs(q, scales, kv)
    return get_impl_by_name(_SPARSE, impl)(q, scales, weights, kv, metadata)
