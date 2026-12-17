"""Public SSD preprocessing operator."""

from ..utils.registry import get_impl_by_name, register_impl, register_operator

_chunk_cumsum_triton_fn = None
_chunk_cumsum_torch_native_fn = None


@register_impl("mamba.ssd_chunk_cumsum_fwd", "auto")
@register_impl("mamba.ssd_chunk_cumsum_fwd", "triton")
def _chunk_cumsum_triton(dt, A, chunk_size, dt_bias, dt_softplus, dt_limit):
    if chunk_size > 512:
        raise ValueError("Triton requires chunk_size <= 512")
    global _chunk_cumsum_triton_fn
    if _chunk_cumsum_triton_fn is None:
        from ...implementation.triton.mamba.ssd_chunk_cumsum import _chunk_cumsum_fwd

        _chunk_cumsum_triton_fn = _chunk_cumsum_fwd
    return _chunk_cumsum_triton_fn(dt, A, chunk_size, dt_bias, dt_softplus, dt_limit)


@register_impl("mamba.ssd_chunk_cumsum_fwd", "torch_native")
def _chunk_cumsum_torch_native(dt, A, chunk_size, dt_bias, dt_softplus, dt_limit):
    global _chunk_cumsum_torch_native_fn
    if _chunk_cumsum_torch_native_fn is None:
        from ...implementation.torch_native.mamba.ssd_chunk_cumsum import chunk_cumsum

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
    softplus and dt_limit in order. chunk_size must be positive.
    The default Triton implementation supports up to 512 tokens per chunk.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if dt.ndim != 3 or A.shape != (dt.shape[-1],):
        raise ValueError("expected dt [batch, length, heads] and A [heads]")
    if dt_bias is not None and dt_bias.shape != A.shape:
        raise ValueError("dt_bias must match A")

    return get_impl_by_name("mamba.ssd_chunk_cumsum_fwd", impl)(
        dt, A, chunk_size, dt_bias, dt_softplus, dt_limit
    )
