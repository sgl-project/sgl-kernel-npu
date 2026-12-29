"""Rescore selected blocks with the consumer's query and per-row lengths."""

from ..utils.a3_int8 import A3_INT8_IMPL, get_a3_int8_indexer_ops
from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_COMPUTE = "indexer.quant_sparse_lightning_indexer"
_METADATA = "indexer.quant_sparse_lightning_indexer_metadata"
_torch_native_fn = None


@register_impl(_COMPUTE, "auto", supported_generations={Generation.ARCH22})
@register_impl(_COMPUTE, A3_INT8_IMPL, supported_generations={Generation.ARCH22})
def _a3_int8_quant_sparse_lightning_indexer(
    q, k, weights, q_scale, k_scale, topk, quant_mode, **kwargs
):
    backend = get_a3_int8_indexer_ops(quant_mode)
    return backend.quant_sparse_lightning_indexer(
        q, k, weights, q_scale, k_scale, topk, quant_mode, **kwargs
    )


@register_impl(_COMPUTE, "torch_native")
def _torch_quant_sparse_lightning_indexer(*args, **kwargs):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.indexer.quant_sparse_lightning_indexer import (
            quant_sparse_lightning_indexer,
        )

        _torch_native_fn = quant_sparse_lightning_indexer
    return _torch_native_fn(*args, **kwargs)


@register_impl(_METADATA, "auto", supported_generations={Generation.ARCH22})
@register_impl(_METADATA, A3_INT8_IMPL, supported_generations={Generation.ARCH22})
def _a3_int8_quant_sparse_lightning_indexer_metadata(
    num_heads_q, num_heads_k, head_dim, topk, quant_mode, **kwargs
):
    backend = get_a3_int8_indexer_ops(quant_mode)
    return backend.quant_sparse_lightning_indexer_metadata(
        num_heads_q, num_heads_k, head_dim, topk, quant_mode, **kwargs
    )


@register_operator(_COMPUTE)
def quant_sparse_lightning_indexer(
    q,
    k,
    weights,
    q_scale,
    k_scale,
    topk,
    quant_mode,
    *,
    candidate_block_indices,
    candidate_block_length,
    candidate_block_size=8,
    impl="auto",
    **kwargs,
):
    """Return logical top-k indices and an empty values tensor. Auto selects A3 INT8.

    INT8 q [T,H,128] scores paged keys k [P,S,1,128] with FP16 weights and
    scales. Only the first length[t] blocks of indices [T,1,2048] participate.
    """
    return get_impl_by_name(_COMPUTE, impl)(
        q,
        k,
        weights,
        q_scale,
        k_scale,
        topk,
        quant_mode,
        candidate_block_indices=candidate_block_indices,
        candidate_block_length=candidate_block_length,
        candidate_block_size=candidate_block_size,
        **kwargs,
    )


@register_operator(_METADATA)
def quant_sparse_lightning_indexer_metadata(
    num_heads_q,
    num_heads_k,
    head_dim,
    topk,
    quant_mode,
    *,
    candidate_block_length,
    candidate_block_size=8,
    impl="auto",
    **kwargs,
):
    """Auto builds the A3 INT8 schedule from this batch's int32 [T,1] block counts."""
    return get_impl_by_name(_METADATA, impl)(
        num_heads_q,
        num_heads_k,
        head_dim,
        topk,
        quant_mode,
        candidate_block_length=candidate_block_length,
        candidate_block_size=candidate_block_size,
        **kwargs,
    )
