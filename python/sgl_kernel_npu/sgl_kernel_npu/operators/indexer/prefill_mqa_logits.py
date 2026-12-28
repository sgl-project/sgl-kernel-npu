# SPDX-License-Identifier: Apache-2.0
"""Token-major MXFP4 index scores for Ascend 950 prefill."""

from typing import NamedTuple

import torch

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_GATHER = "indexer.gather_mqa_pages"
_DENSE = "indexer.prefill_mqa_logits"
_SPARSE_META = "indexer.prefill_sparse_mqa_logits_metadata"
_SPARSE = "indexer.prefill_sparse_mqa_logits"
_ARCH35 = {Generation.ARCH35}


@register_impl(_GATHER, "auto", supported_generations=_ARCH35)
@register_impl(_GATHER, "triton", supported_generations=_ARCH35)
def _gather(cache, pages):
    from ...implementation.triton.indexer.gather_mqa_pages import gather_mqa_pages

    return gather_mqa_pages(cache, pages)


@register_impl(_GATHER, "torch_native", supported_generations=_ARCH35)
def _gather_native(cache, pages):
    size = cache.size(1) // 68
    selected = cache.index_select(0, pages)
    keys, scales = selected.split((size * 64, size * 4), dim=1)
    return keys.contiguous().view(-1, 64), scales.contiguous().view(-1, 4)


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


def _views(q, scales, kv):
    keys, key_scales = kv
    query = (q.view(torch.int8), scales.view(*q.shape[:2], 4).view(torch.int16))
    return query, (keys.view(torch.int8), key_scales.view(torch.int16))


@register_impl(_DENSE, "auto", supported_generations=_ARCH35)
@register_impl(_DENSE, "deepgemm", supported_generations=_ARCH35)
def _dense(q, scales, weights, kv, starts, ends, width):
    import deep_gemm

    query, keys = _views(q, scales, kv)
    return deep_gemm.fp8_fp4_mqa_logits(query, keys, weights, starts, ends, width)


@register_operator(_DENSE)
def prefill_mqa_logits(q, scales, weights, kv, starts, ends, width, *, impl="auto"):
    """Score [starts[r], ends[r]) in gathered KV into BF16 [R,width].

    Q and scales are packed uint8 [R,H,64] and [R,H,2,2]. Head weights
    are BF16 [R,H]. Bounds are contiguous int32 [R]. Column zero is the
    first visible key of the request, regardless of its offset in KV.
    """
    return get_impl_by_name(_DENSE, impl)(q, scales, weights, kv, starts, ends, width)


class _SparseMetadata(NamedTuple):
    schedule: torch.Tensor
    capacity: int
    block_size: int


@register_impl(_SPARSE_META, "auto", supported_generations=_ARCH35)
@register_impl(_SPARSE_META, "deepgemm", supported_generations=_ARCH35)
def _metadata(starts, ends, num_keys, blocks, block_size):
    import deep_gemm

    schedule = deep_gemm.get_sparse_mqa_logits_metadata(
        starts, ends, num_keys, blocks, torch.int8, block_size
    )
    return _SparseMetadata(schedule, blocks.size(1), block_size)


@register_operator(_SPARSE_META)
def prefill_sparse_mqa_logits_metadata(
    starts, ends, num_keys, blocks, block_size, *, impl="auto"
):
    """Prepare a schedule shared by sparse layers scoring the same rows.

    blocks[R,B] holds sorted absolute block IDs in the concatenated KV.
    The first min(B, ceil((end-start)/block_size)) entries must be unique
    and visible. The remaining entries are padding.
    """
    return get_impl_by_name(_SPARSE_META, impl)(
        starts, ends, num_keys, blocks, block_size
    )


@register_impl(_SPARSE, "auto", supported_generations=_ARCH35)
@register_impl(_SPARSE, "deepgemm", supported_generations=_ARCH35)
def _sparse(q, scales, weights, kv, metadata):
    import deep_gemm

    query, keys = _views(q, scales, kv)
    return deep_gemm.fp8_fp4_sparse_mqa_logits(
        query, keys, weights, metadata.schedule, metadata.capacity, metadata.block_size
    )


@register_operator(_SPARSE)
def prefill_sparse_mqa_logits(q, scales, weights, kv, metadata, *, impl="auto"):
    """Return BF16 logits in compact candidate order for each query."""
    return get_impl_by_name(_SPARSE, impl)(q, scales, weights, kv, metadata)
