"""Public SSD chunk operator."""

from ..utils.registry import get_impl_by_name, register_impl, register_operator
from ._ssd_utils import _ensure_last_dim_contiguous

_chunk_state_varlen_triton_fn = None
_chunk_state_varlen_torch_native_fn = None


@register_impl("mamba.ssd_chunk_state_varlen", "auto")
@register_impl("mamba.ssd_chunk_state_varlen", "triton")
def _chunk_state_varlen_triton(
    B, x, dt, dA_cumsum, cu_seqlens, chunk_states, initial_states=None
):
    global _chunk_state_varlen_triton_fn
    if _chunk_state_varlen_triton_fn is None:
        from ...implementation.triton.mamba.ssd_chunk_state_varlen import (
            chunk_state_varlen,
        )

        _chunk_state_varlen_triton_fn = chunk_state_varlen
    return _chunk_state_varlen_triton_fn(
        B, x, dt, dA_cumsum, cu_seqlens, chunk_states, initial_states=initial_states
    )


@register_impl(
    "mamba.ssd_chunk_state_varlen",
    "torch_native",
)
def _chunk_state_varlen_torch_native(
    B, x, dt, dA_cumsum, cu_seqlens, chunk_states, initial_states=None
):
    global _chunk_state_varlen_torch_native_fn
    if _chunk_state_varlen_torch_native_fn is None:
        from ...implementation.torch_native.mamba.ssd_chunk_state_varlen import (
            chunk_state_varlen,
        )

        _chunk_state_varlen_torch_native_fn = chunk_state_varlen
    return _chunk_state_varlen_torch_native_fn(
        B, x, dt, dA_cumsum, cu_seqlens, chunk_states, initial_states=initial_states
    )


@register_operator("mamba.ssd_chunk_state_varlen")
def ssd_chunk_state_varlen(
    B,
    x,
    dt,
    dA_cumsum,
    cu_seqlens,
    chunk_states,
    initial_states=None,
    *,
    impl="auto",
):
    """Rebuild each packed request's final SSM state (prefill step 6).

    Inputs are packed: x [total, nheads, headdim], B [total, ngroups,
    dstate], dt/dA_cumsum [nheads, nchunks, chunk_size], chunk_states
    [nchunks, nheads, headdim, dstate]; cu_seqlens [R+1] delimits the
    requests. Requests starting inside their tail chunk take their
    initial state instead of the boundary chunk state. The same entry
    point serves prefix-cache tracking points by passing shifted
    cu_seqlens bounds. Empty or reversed intervals return zero states. Other interval bounds
    must be valid.

    Args:
        B (Tensor): [total, ngroups, dstate] SSM coefficients.
        x (Tensor): [total, nheads, headdim] input.
        dt, dA_cumsum (Tensor): [nheads, nchunks, chunk_size] steps and decay.
        cu_seqlens (Tensor): [R+1] prefix sum or tracking interval boundaries.
        chunk_states (Tensor): [nchunks, nheads, headdim, dstate] entry states.
        initial_states (Tensor, optional): [R, nheads, headdim, dstate].
        impl (str): "auto", "triton" or "torch_native". Default: "auto".
    """
    if x.ndim != 3 or B.ndim != 3 or B.shape[0] != x.shape[0]:
        raise ValueError("B and x must be 3-D with matching length")
    length, heads, headdim = x.shape
    if not B.shape[1] or heads % B.shape[1]:
        raise ValueError("B groups must divide heads")
    if (
        dt.ndim != 3
        or dt.shape[0] != heads
        or dt.shape[-1] <= 0
        or dA_cumsum.shape != dt.shape
    ):
        raise ValueError(
            "dt and dA_cumsum must be [heads, chunks, positive chunk_size]"
        )
    _, nchunks, chunk_size = dt.shape
    if nchunks != (length + chunk_size - 1) // chunk_size:
        raise ValueError("dt must cover the input sequence with physical chunks")
    state_shape = (heads, headdim, B.shape[2])
    if chunk_states.shape != (nchunks, *state_shape):
        raise ValueError("chunk_states must provide one state per chunk")
    if cu_seqlens.ndim != 1 or not cu_seqlens.numel():
        raise ValueError("cu_seqlens must be a nonempty vector")
    if initial_states is not None and initial_states.shape != (
        cu_seqlens.numel() - 1,
        *state_shape,
    ):
        raise ValueError("initial_states must provide one state per request")
    return get_impl_by_name("mamba.ssd_chunk_state_varlen", impl)(
        _ensure_last_dim_contiguous(B),
        _ensure_last_dim_contiguous(x),
        dt,
        dA_cumsum,
        cu_seqlens,
        chunk_states,
        initial_states,
    )
