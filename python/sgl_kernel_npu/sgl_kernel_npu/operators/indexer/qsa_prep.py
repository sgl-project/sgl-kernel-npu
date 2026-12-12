"""Public operators for fused QSA indexer prep & logical-to-physical slot mapping."""

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

__all__ = [
    "qsa_index_q_norm_rope_store",
    "qsa_index_k_compress_store",
    "qsa_logical_to_physical",
]

_qsa_prep_triton_mod = None
_qsa_prep_torch_mod = None


def _get_triton_mod():
    global _qsa_prep_triton_mod
    if _qsa_prep_triton_mod is None:
        from ...implementation.triton.indexer import qsa_prep as mod

        _qsa_prep_triton_mod = mod
    return _qsa_prep_triton_mod


def _get_torch_mod():
    global _qsa_prep_torch_mod
    if _qsa_prep_torch_mod is None:
        from ...implementation.torch_native.indexer import qsa_prep as mod

        _qsa_prep_torch_mod = mod
    return _qsa_prep_torch_mod


@register_impl(
    "indexer.qsa_index_q_norm_rope_store",
    "auto",
    supported_generations={Generation.ARCH22, Generation.ARCH35},
)
@register_impl(
    "indexer.qsa_index_q_norm_rope_store",
    "triton",
    supported_generations={Generation.ARCH22, Generation.ARCH35},
)
def _q_prep_triton(*args, **kwargs):
    return _get_triton_mod().qsa_index_q_norm_rope_store(*args, **kwargs)


@register_impl(
    "indexer.qsa_index_q_norm_rope_store",
    "torch_native",
    supported_generations={Generation.ARCH22, Generation.ARCH35},
)
def _q_prep_torch(*args, **kwargs):
    return _get_torch_mod().qsa_index_q_norm_rope_store(*args, **kwargs)


@register_operator("indexer.qsa_index_q_norm_rope_store")
def qsa_index_q_norm_rope_store(
    qk,
    positions,
    cos_sin_cache,
    axis_map,
    weight,
    cache_loc,
    key_state_buffer,
    rope_position_buffer,
    num_q_heads,
    rotary_dim,
    eps,
    is_neox_style,
    q_heads_padded=None,
    out_dtype=None,
    *,
    impl="auto",
):
    """Fused QSA index-Q GemmaRMSNorm + (M)RoPE + raw-K and position ring store."""
    return get_impl_by_name("indexer.qsa_index_q_norm_rope_store", impl)(
        qk,
        positions,
        cos_sin_cache,
        axis_map,
        weight,
        cache_loc,
        key_state_buffer,
        rope_position_buffer,
        num_q_heads,
        rotary_dim,
        eps,
        is_neox_style,
        q_heads_padded=q_heads_padded,
        out_dtype=out_dtype,
    )


@register_impl(
    "indexer.qsa_index_k_compress_store",
    "auto",
    supported_generations={Generation.ARCH22, Generation.ARCH35},
)
@register_impl(
    "indexer.qsa_index_k_compress_store",
    "triton",
    supported_generations={Generation.ARCH22, Generation.ARCH35},
)
def _k_compress_triton(*args, **kwargs):
    return _get_triton_mod().qsa_index_k_compress_store(*args, **kwargs)


@register_impl(
    "indexer.qsa_index_k_compress_store",
    "torch_native",
    supported_generations={Generation.ARCH22, Generation.ARCH35},
)
def _k_compress_torch(*args, **kwargs):
    return _get_torch_mod().qsa_index_k_compress_store(*args, **kwargs)


@register_operator("indexer.qsa_index_k_compress_store")
def qsa_index_k_compress_store(
    key_state_buffer,
    group_locs,
    rope_position_buffer,
    cos_sin_cache,
    axis_map,
    weight,
    write_locs,
    compressed_k_buffer,
    compress_ratio,
    rotary_dim,
    eps,
    is_neox_style,
    *,
    impl="auto",
):
    """Fused QSA pending-ring gather + FP32 mean + GemmaRMSNorm + (M)RoPE + store."""
    return get_impl_by_name("indexer.qsa_index_k_compress_store", impl)(
        key_state_buffer,
        group_locs,
        rope_position_buffer,
        cos_sin_cache,
        axis_map,
        weight,
        write_locs,
        compressed_k_buffer,
        compress_ratio,
        rotary_dim,
        eps,
        is_neox_style,
    )


@register_impl(
    "indexer.qsa_logical_to_physical",
    "auto",
    supported_generations={Generation.ARCH22, Generation.ARCH35},
)
@register_impl(
    "indexer.qsa_logical_to_physical",
    "triton",
    supported_generations={Generation.ARCH22, Generation.ARCH35},
)
def _l2p_triton(*args, **kwargs):
    return _get_triton_mod().qsa_logical_to_physical(*args, **kwargs)


@register_impl(
    "indexer.qsa_logical_to_physical",
    "torch_native",
    supported_generations={Generation.ARCH22, Generation.ARCH35},
)
def _l2p_torch(*args, **kwargs):
    return _get_torch_mod().qsa_logical_to_physical(*args, **kwargs)


@register_operator("indexer.qsa_logical_to_physical")
def qsa_logical_to_physical(
    logical_indices,
    sequence_ids,
    sequence_lengths,
    table,
    row_req_pool_indices=None,
    *,
    query_positions=None,
    dense_prefix_limit=0,
    block_compress_ratio=1,
    impl="auto",
):
    """Fused bounds-checked QSA logical-to-physical KV slot lookup."""
    return get_impl_by_name("indexer.qsa_logical_to_physical", impl)(
        logical_indices,
        sequence_ids,
        sequence_lengths,
        table,
        row_req_pool_indices=row_req_pool_indices,
        query_positions=query_positions,
        dense_prefix_limit=dense_prefix_limit,
        block_compress_ratio=block_compress_ratio,
    )
