"""Rescore the source indexer's candidate blocks using a new query and schedule."""

from ..utils.a3_int8 import A3_INT8_IMPL
from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator
from .indexer_utils import a3_int8_indexer_ops


@register_impl(
    "indexer.quant_sparse_lightning_indexer",
    A3_INT8_IMPL,
    supported_generations={Generation.ARCH22},
)
def _a3_int8_quant_sparse_lightning_indexer(
    q, k, weights, q_scale, k_scale, topk, quant_mode, **kwargs
):
    ops = a3_int8_indexer_ops(quant_mode)
    return ops.quant_sparse_lightning_indexer(
        q, k, weights, q_scale, k_scale, topk, quant_mode, **kwargs
    )


@register_impl(
    "indexer.quant_sparse_lightning_indexer_metadata",
    A3_INT8_IMPL,
    supported_generations={Generation.ARCH22},
)
def _a3_int8_quant_sparse_lightning_indexer_metadata(
    num_heads_q, num_heads_k, head_dim, topk, quant_mode, **kwargs
):
    ops = a3_int8_indexer_ops(quant_mode)
    return ops.quant_sparse_lightning_indexer_metadata(
        num_heads_q, num_heads_k, head_dim, topk, quant_mode, **kwargs
    )


@register_operator("indexer.quant_sparse_lightning_indexer")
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
    impl,
    **kwargs,
):
    """Return indices and optional values within the supplied candidate blocks."""
    return get_impl_by_name("indexer.quant_sparse_lightning_indexer", impl)(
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


@register_operator("indexer.quant_sparse_lightning_indexer_metadata")
def quant_sparse_lightning_indexer_metadata(
    num_heads_q,
    num_heads_k,
    head_dim,
    topk,
    quant_mode,
    *,
    candidate_block_length,
    candidate_block_size=8,
    impl,
    **kwargs,
):
    """Build a new schedule using the source's per-query candidate lengths."""
    return get_impl_by_name("indexer.quant_sparse_lightning_indexer_metadata", impl)(
        num_heads_q,
        num_heads_k,
        head_dim,
        topk,
        quant_mode,
        candidate_block_length=candidate_block_length,
        candidate_block_size=candidate_block_size,
        **kwargs,
    )
