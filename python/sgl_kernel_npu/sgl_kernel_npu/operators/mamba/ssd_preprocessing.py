"""Ascend SSD cumsum, state passing and chunked matrix multiply."""

from ..utils.registry import get_impl_by_name, register_impl, register_operator


@register_impl("mamba.ssd_chunk_cumsum_fwd", "auto")
def _chunk_cumsum_triton(dt, A, chunk_size, dt_bias, dt_softplus, dt_limit):
    from ...implementation.triton.mamba.ssd_chunk_cumsum import _chunk_cumsum_fwd

    return _chunk_cumsum_fwd(dt, A, chunk_size, dt_bias, dt_softplus, dt_limit)


@register_operator("mamba.ssd_chunk_cumsum_fwd")
def ssd_chunk_cumsum_fwd(
    dt, A, chunk_size, dt_bias=None, dt_softplus=False, dt_limit=(0.0, float("inf"))
):
    """Transform dt and return the FP32 per-chunk cumsum of A * dt and dt."""
    return get_impl_by_name("mamba.ssd_chunk_cumsum_fwd", "auto")(
        dt, A, chunk_size, dt_bias, dt_softplus, dt_limit
    )


@register_impl("mamba.ssd_state_passing_fwd", "auto")
def _state_passing_triton(
    states,
    dA_cumsum,
    initial_states,
    seq_idx,
    chunk_size,
    out_dtype,
    is_cont_batched,
    chunk_offsets,
):
    from ...implementation.triton.mamba.ssd_state_passing import _state_passing_fwd

    return _state_passing_fwd(
        states,
        dA_cumsum,
        initial_states,
        seq_idx,
        chunk_size,
        out_dtype,
        is_cont_batched,
        chunk_offsets,
    )


@register_operator("mamba.ssd_state_passing_fwd")
def ssd_state_passing_fwd(
    states,
    dA_cumsum,
    initial_states=None,
    seq_idx=None,
    chunk_size=None,
    out_dtype=None,
    is_cont_batched=False,
    chunk_offsets=None,
):
    """Propagate the recurrence across chunks and return boundary and final states."""
    return get_impl_by_name("mamba.ssd_state_passing_fwd", "auto")(
        states,
        dA_cumsum,
        initial_states,
        seq_idx,
        chunk_size,
        out_dtype,
        is_cont_batched,
        chunk_offsets,
    )


@register_impl("mamba.ssd_bmm_chunk_fwd", "auto")
def _bmm_chunk_triton(a, b, chunk_size, seq_idx, output_dtype, causal):
    from ...implementation.triton.mamba.ssd_bmm import _bmm_chunk_fwd

    return _bmm_chunk_fwd(
        a, b, chunk_size, seq_idx=seq_idx, causal=causal, output_dtype=output_dtype
    )


@register_operator("mamba.ssd_bmm_chunk_fwd")
def ssd_bmm_chunk_fwd(
    a, b, chunk_size, seq_idx=None, output_dtype=None, *, causal=False
):
    """Compute pairwise products within each chunk and mask cross-request rows.

    With causal=True, tiles strictly above the diagonal may be skipped and
    their output is undefined.
    """
    return get_impl_by_name("mamba.ssd_bmm_chunk_fwd", "auto")(
        a, b, chunk_size, seq_idx, output_dtype, causal
    )
