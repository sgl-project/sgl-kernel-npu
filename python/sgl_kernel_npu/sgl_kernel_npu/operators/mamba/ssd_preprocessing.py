"""Public SSD cumsum, state passing and chunked matrix multiply."""

from functools import lru_cache

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_ARCH22 = {Generation.ARCH22}


@lru_cache(maxsize=1)
def _cumsum_kernel():
    from ...implementation.triton.mamba.ssd_chunk_cumsum import _chunk_cumsum_fwd

    return _chunk_cumsum_fwd


@lru_cache(maxsize=1)
def _state_passing_kernel():
    from ...implementation.triton.mamba.ssd_state_passing import _state_passing_fwd

    return _state_passing_fwd


@lru_cache(maxsize=1)
def _bmm_kernel():
    from ...implementation.triton.mamba.ssd_bmm import _bmm_chunk_fwd

    return _bmm_chunk_fwd


@lru_cache(maxsize=1)
def _native():
    from ...implementation.torch_native.mamba import ssd_preprocessing

    return ssd_preprocessing


@register_impl("mamba.ssd_chunk_cumsum_fwd", "auto", supported_generations=_ARCH22)
@register_impl("mamba.ssd_chunk_cumsum_fwd", "triton", supported_generations=_ARCH22)
def _chunk_cumsum_triton(dt, A, chunk_size, dt_bias, dt_softplus, dt_limit):
    return _cumsum_kernel()(dt, A, chunk_size, dt_bias, dt_softplus, dt_limit)


@register_impl(
    "mamba.ssd_chunk_cumsum_fwd", "torch_native", supported_generations=_ARCH22
)
def _chunk_cumsum_torch_native(dt, A, chunk_size, dt_bias, dt_softplus, dt_limit):
    return _native().chunk_cumsum(dt, A, chunk_size, dt_bias, dt_softplus, dt_limit)


@register_operator("mamba.ssd_chunk_cumsum_fwd")
def ssd_chunk_cumsum_fwd(
    dt,
    A,
    chunk_size,
    dt_bias=None,
    dt_softplus=False,
    dt_limit=(0.0, float("inf")),
    *,
    impl="auto",
):
    """Return (cumulative A * dt, transformed dt) as FP32 [B, H, C, K].

    dt is [B, L, H]. A and optional dt_bias are [H]. Apply bias, optional
    softplus and dt_limit in order. The default implementation is Triton.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if dt.ndim != 3 or A.shape != (dt.shape[-1],):
        raise ValueError("dt must be [batch, seqlen, nheads] and A must be [nheads]")
    if dt_bias is not None and dt_bias.shape != A.shape:
        raise ValueError("dt_bias must have the same shape as A")

    return get_impl_by_name("mamba.ssd_chunk_cumsum_fwd", impl)(
        dt, A, chunk_size, dt_bias, dt_softplus, dt_limit
    )


@register_impl("mamba.ssd_state_passing_fwd", "auto", supported_generations=_ARCH22)
@register_impl("mamba.ssd_state_passing_fwd", "triton", supported_generations=_ARCH22)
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
    return _state_passing_kernel()(
        states,
        dA_cumsum,
        initial_states,
        seq_idx,
        chunk_size,
        out_dtype,
        is_cont_batched,
        chunk_offsets,
    )


@register_impl(
    "mamba.ssd_state_passing_fwd", "torch_native", supported_generations=_ARCH22
)
def _state_passing_torch_native(
    states,
    dA_cumsum,
    initial_states,
    seq_idx,
    chunk_size,
    out_dtype,
    is_cont_batched,
    chunk_offsets,
):
    return _native().state_passing(
        states,
        dA_cumsum,
        initial_states,
        seq_idx,
        chunk_size,
        out_dtype,
        is_cont_batched,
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
    *,
    impl="auto",
):
    """Return chunk entry states [B, C, H, D] and FP32 final states [B, H, D].

    states is [B, C, H, D] and dA_cumsum is [B, H, C, K]. Packed warm
    prefill takes per-request initial_states, seq_idx and logical chunk
    offsets. The default implementation is Triton.
    """
    batch, nchunks, nheads, dim = states.shape
    if chunk_size is None:
        chunk_size = dA_cumsum.shape[-1]
    if chunk_size <= 0 or dA_cumsum.shape != (batch, nheads, nchunks, chunk_size):
        raise ValueError("dA_cumsum must be [batch, nheads, nchunks, chunk_size]")
    if seq_idx is not None and (
        seq_idx.ndim != 2
        or seq_idx.shape[0] != batch
        or (seq_idx.shape[1] + chunk_size - 1) // chunk_size != nchunks
    ):
        raise ValueError("seq_idx must be [batch, seqlen] for the given chunks")
    if initial_states is not None:
        if is_cont_batched:
            if batch != 1 or seq_idx is None or chunk_offsets is None:
                raise ValueError(
                    "packed initial states require one batch row, seq_idx and chunk_offsets"
                )
            if (
                initial_states.ndim != 3
                or initial_states.shape[0] == 0
                or initial_states.shape[1:] != (nheads, dim)
            ):
                raise ValueError(
                    "packed initial_states must be [requests, nheads, dim]"
                )
            if chunk_offsets.ndim != 1:
                raise ValueError("chunk_offsets must be a 1-D tensor")
        elif initial_states.shape != (batch, nheads, dim):
            raise ValueError("initial_states must be [batch, nheads, dim]")

    return get_impl_by_name("mamba.ssd_state_passing_fwd", impl)(
        states,
        dA_cumsum,
        initial_states,
        seq_idx,
        chunk_size,
        out_dtype,
        is_cont_batched,
        chunk_offsets,
    )


@register_impl("mamba.ssd_bmm_chunk_fwd", "auto", supported_generations=_ARCH22)
@register_impl("mamba.ssd_bmm_chunk_fwd", "triton", supported_generations=_ARCH22)
def _bmm_chunk_triton(a, b, chunk_size, seq_idx, output_dtype, causal):
    return _bmm_kernel()(
        a, b, chunk_size, seq_idx=seq_idx, causal=causal, output_dtype=output_dtype
    )


@register_impl("mamba.ssd_bmm_chunk_fwd", "torch_native", supported_generations=_ARCH22)
def _bmm_chunk_torch_native(a, b, chunk_size, seq_idx, output_dtype, causal):
    return _native().chunk_bmm(a, b, chunk_size, seq_idx, output_dtype)


@register_operator("mamba.ssd_bmm_chunk_fwd")
def ssd_bmm_chunk_fwd(
    a, b, chunk_size, seq_idx=None, output_dtype=None, *, causal=False, impl="auto"
):
    """Compute chunk-local products of [B, L, F] or [B, L, G, F] inputs.

    Mismatched request IDs are masked. With causal=True, tiles strictly above
    the diagonal may be skipped. The default implementation is Triton.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if a.ndim not in (3, 4) or a.shape != b.shape:
        raise ValueError("a and b must have matching [B, L, F] or [B, L, G, F] shapes")
    if seq_idx is not None and seq_idx.shape != a.shape[:2]:
        raise ValueError("seq_idx must match the batch and sequence dimensions")

    return get_impl_by_name("mamba.ssd_bmm_chunk_fwd", impl)(
        a, b, chunk_size, seq_idx, output_dtype, causal
    )
