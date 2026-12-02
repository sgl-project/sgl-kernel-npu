"""Public Ascend950 HiSparse operator."""

import torch

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_OP = "indexer.fused_quant_lightning_indexer_manage_full_visible"
_SUPPORTED_GENERATIONS = (Generation.ARCH35,)
_torch_native_fn = None


@register_impl(_OP, "auto", supported_generations=_SUPPORTED_GENERATIONS)
@register_impl(_OP, "ascendc", supported_generations=_SUPPORTED_GENERATIONS)
def _ascendc_impl(*args, **kwargs) -> None:
    torch.ops.npu.fused_quant_lightning_indexer_manage_full_visible.default(
        *args, **kwargs
    )


@register_impl(_OP, "torch_native", supported_generations=_SUPPORTED_GENERATIONS)
def _torch_native_impl(*args, **kwargs) -> None:
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.indexer.fused_quant_lightning_indexer_manage_full_visible import (
            fused_quant_lightning_indexer_manage_full_visible as reference,
        )

        _torch_native_fn = reference
    _torch_native_fn(*args, **kwargs)


@register_operator(_OP)
def fused_quant_lightning_indexer_manage_full_visible(
    query,
    weights,
    key,
    query_scale,
    key_scale,
    block_table,
    query_ends,
    lengths,
    cache_tokens,
    request_state,
    pool_entries,
    slot_pool,
    topk_sources,
    topk_slots,
    topk_miss_counts,
    miss_sources,
    miss_slots,
    miss_counts,
    *,
    impl="auto",
) -> None:
    """Compute causal TopK from FP8 queries and keys and update resident slots.

    For T query rows and H heads (32 or 64), ``query`` is FP8 E4M3FN
    [T, H, 128]. Per-head ``weights`` (BF16) and ``query_scale`` (FP32)
    both have shape [T, H]. For K physical pages, ``key`` is FP8 E4M3FN
    [K, 128, 1, 128] and ``key_scale`` is FP32 [K, 128, 1].

    All metadata and output tensors are contiguous int32. For B requests
    and P page-table columns, ``block_table[B, P]`` maps logical pages to
    physical pages. The [B] vectors ``query_ends``, ``lengths``,
    ``cache_tokens``, ``request_state``, and ``pool_entries`` give cumulative
    query ends, final KV lengths, cache capacities, residency states, and
    slot-map row indices, respectively.

    The operator updates ``slot_pool[R, 128 * P]``, the R-row source-to-slot
    map, in place. For each query it writes source IDs and slots to
    ``topk_sources`` and ``topk_slots`` (both [T, 2048]) and the miss count
    to ``topk_miss_counts[T]``. For each request it writes the copy plan to
    ``miss_sources`` and ``miss_slots`` (both [B, 32768]) and the number of
    valid entries, including refresh copies, to ``miss_counts[B]``. All
    outputs are caller-provided. The function returns None.

    Both auto and ascendc select the native 3510 operator. The torch_native
    implementation computes an eager PyTorch reference on CPU.
    See the operator README for the complete tensor contract.
    """
    get_impl_by_name(_OP, impl)(
        query,
        weights,
        key,
        query_scale,
        key_scale,
        block_table,
        query_ends,
        lengths,
        cache_tokens,
        request_state,
        pool_entries,
        slot_pool,
        topk_sources,
        topk_slots,
        topk_miss_counts,
        miss_sources,
        miss_slots,
        miss_counts,
    )
