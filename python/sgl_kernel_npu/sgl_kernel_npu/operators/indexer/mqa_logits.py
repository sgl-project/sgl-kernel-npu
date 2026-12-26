from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_ARCH35 = {Generation.ARCH35}


@register_impl("indexer.mqa_logits", "auto", supported_generations=_ARCH35)
@register_impl("indexer.mqa_logits", "deep_gemm", supported_generations=_ARCH35)
def _mqa_logits(q, kv, weights, starts, ends, block_indices=None, block_size=16):
    from ...implementation.deep_gemm.indexer import mqa_logits

    return mqa_logits(q, kv, weights, starts, ends, block_indices, block_size)


@register_impl("indexer.mqa_logits", "torch_native", supported_generations=_ARCH35)
def _mqa_logits_ref(q, kv, weights, starts, ends, block_indices=None, block_size=16):
    from ...implementation.torch_native.indexer.mqa_logits import mqa_logits

    return mqa_logits(q, kv, weights, starts, ends, block_indices, block_size)


@register_operator("indexer.mqa_logits")
def mqa_logits(
    q, kv, weights, starts, ends, block_indices=None, block_size=16, *, impl="auto"
):
    """Score contiguous key ranges or a sorted selection of key blocks.

    Args:
        q: FP8 or packed FP4 queries [T, H, D] paired with int16 scales [T, H, D/64].
        kv: Keys [L, D] in the same format paired with int16 scales [L, D/64].
        weights: BF16 head weights [T, H].
        starts: Inclusive first key per query, int32 [T].
        ends: Exclusive end per query, int32 [T].
        block_indices: Optional int32 [T, C] sorted block IDs. Block i starts
            at i * block_size + start % block_size.
        block_size: Sparse block length, 8 or 16.
        impl: "auto" selects "deep_gemm" on arch35. Use "torch_native" for reference.

    Returns:
        BF16 [T, L] or [T, C * block_size]. Only selected keys occupy the
        valid prefix of each row. Ignore the remaining columns.
    """
    return get_impl_by_name("indexer.mqa_logits", impl)(
        q, kv, weights, starts, ends, block_indices, block_size
    )


@register_impl("indexer.paged_mqa_logits", "auto", supported_generations=_ARCH35)
@register_impl("indexer.paged_mqa_logits", "deep_gemm", supported_generations=_ARCH35)
def _paged_mqa_logits(q, kv_cache, weights, context_lens, block_table, request_ids):
    from ...implementation.deep_gemm.indexer import paged_mqa_logits

    return paged_mqa_logits(
        q, kv_cache, weights, context_lens, block_table, request_ids
    )


@register_impl(
    "indexer.paged_mqa_logits", "torch_native", supported_generations=_ARCH35
)
def _paged_mqa_logits_ref(q, kv_cache, weights, context_lens, block_table, request_ids):
    from ...implementation.torch_native.indexer.mqa_logits import paged_mqa_logits

    return paged_mqa_logits(
        q, kv_cache, weights, context_lens, block_table, request_ids
    )


@register_operator("indexer.paged_mqa_logits")
def paged_mqa_logits(
    q, kv_cache, weights, context_lens, block_table, request_ids, *, impl="auto"
):
    """Score a page-major quantized key cache in logical page order.

    Args:
        q: FP8 or packed FP4 queries [T, 1, H, D] paired with int16 scales.
        kv_cache: uint8 [P, S, 1, W]. Each page stores all key bytes first,
            then all scale bytes. W is the combined byte count per key.
        weights: BF16 head weights [T, H].
        context_lens: int32 [T, 1] valid lengths. The final query of each
            request must have its longest context.
        block_table: int32 [T, N] physical page IDs in logical order.
        request_ids: int32 [T]. Group queries of a request consecutively
            and use the same page mapping for all of them.
        impl: "auto" selects "deep_gemm" on arch35. Use "torch_native" for reference.

    Returns:
        BF16 [T, N * S]. Only the first context_lens[i, 0] scores of row i are defined.
    """
    return get_impl_by_name("indexer.paged_mqa_logits", impl)(
        q, kv_cache, weights, context_lens, block_table, request_ids
    )
