"""Public SSD cumsum, state passing and chunked matrix multiply."""

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_chunk_cumsum_triton_fn = None
_chunk_cumsum_torch_native_fn = None
_state_passing_triton_fn = None
_state_passing_torch_native_fn = None
_bmm_chunk_triton_fn = None
_bmm_chunk_torch_native_fn = None

_ARCH22 = {Generation.ARCH22}


@register_impl("mamba.ssd_chunk_cumsum_fwd", "auto", supported_generations=_ARCH22)
@register_impl("mamba.ssd_chunk_cumsum_fwd", "triton", supported_generations=_ARCH22)
def _chunk_cumsum_triton(dt, A, chunk_size, dt_bias, dt_softplus, dt_limit):
    global _chunk_cumsum_triton_fn
    if _chunk_cumsum_triton_fn is None:
        from ...implementation.triton.mamba.ssd_chunk_cumsum import _chunk_cumsum_fwd

        _chunk_cumsum_triton_fn = _chunk_cumsum_fwd
    return _chunk_cumsum_triton_fn(dt, A, chunk_size, dt_bias, dt_softplus, dt_limit)


@register_impl(
    "mamba.ssd_chunk_cumsum_fwd", "torch_native", supported_generations=_ARCH22
)
def _chunk_cumsum_torch_native(dt, A, chunk_size, dt_bias, dt_softplus, dt_limit):
    global _chunk_cumsum_torch_native_fn
    if _chunk_cumsum_torch_native_fn is None:
        from ...implementation.torch_native.mamba.ssd_preprocessing import chunk_cumsum

        _chunk_cumsum_torch_native_fn = chunk_cumsum
    return _chunk_cumsum_torch_native_fn(
        dt, A, chunk_size, dt_bias, dt_softplus, dt_limit
    )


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

    if len(dt_limit) != 2 or not dt_limit[0] <= dt_limit[1]:
        raise ValueError("dt_limit must contain two bounds in ascending order")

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
):
    global _state_passing_triton_fn
    if _state_passing_triton_fn is None:
        from ...implementation.triton.mamba.ssd_state_passing import _state_passing_fwd

        _state_passing_triton_fn = _state_passing_fwd
    return _state_passing_triton_fn(
        states,
        dA_cumsum,
        initial_states,
        seq_idx,
        chunk_size,
        out_dtype,
        is_cont_batched,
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
):
    global _state_passing_torch_native_fn
    if _state_passing_torch_native_fn is None:
        from ...implementation.torch_native.mamba.ssd_preprocessing import state_passing

        _state_passing_torch_native_fn = state_passing
    return _state_passing_torch_native_fn(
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
    offsets for SGLang API compatibility. Both backends derive offsets from
    seq_idx. Request IDs are nondecreasing and index initial_states directly.
    Gaps from empty requests are supported. With per-batch initial states and
    is_cont_batched=False, the initial state is carried across the whole row.
    The default implementation is Triton.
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
            if nchunks and chunk_offsets.numel() == 0:
                raise ValueError("nonempty packed input requires chunk_offsets")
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
    )


@register_impl("mamba.ssd_bmm_chunk_fwd", "auto", supported_generations=_ARCH22)
@register_impl("mamba.ssd_bmm_chunk_fwd", "triton", supported_generations=_ARCH22)
def _bmm_chunk_triton(a, b, chunk_size, seq_idx, causal, output_dtype):
    global _bmm_chunk_triton_fn
    if _bmm_chunk_triton_fn is None:
        from ...implementation.triton.mamba.ssd_bmm import _bmm_chunk_fwd

        _bmm_chunk_triton_fn = _bmm_chunk_fwd
    return _bmm_chunk_triton_fn(
        a, b, chunk_size, seq_idx=seq_idx, causal=causal, output_dtype=output_dtype
    )


@register_impl("mamba.ssd_bmm_chunk_fwd", "torch_native", supported_generations=_ARCH22)
def _bmm_chunk_torch_native(a, b, chunk_size, seq_idx, causal, output_dtype):
    global _bmm_chunk_torch_native_fn
    if _bmm_chunk_torch_native_fn is None:
        from ...implementation.torch_native.mamba.ssd_preprocessing import chunk_bmm

        _bmm_chunk_torch_native_fn = chunk_bmm
    return _bmm_chunk_torch_native_fn(a, b, chunk_size, seq_idx, output_dtype)


@register_operator("mamba.ssd_bmm_chunk_fwd")
def ssd_bmm_chunk_fwd(
    a, b, chunk_size, seq_idx=None, causal=False, output_dtype=None, *, impl="auto"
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
        a, b, chunk_size, seq_idx, causal, output_dtype
    )
