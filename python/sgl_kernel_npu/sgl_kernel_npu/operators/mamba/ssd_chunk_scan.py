"""Public SSD chunk operator."""

from ..utils.registry import get_impl_by_name, register_impl, register_operator
from ._ssd_utils import _ensure_last_dim_contiguous

_chunk_scan_triton_fn = None
_chunk_scan_torch_native_fn = None


@register_impl("mamba.ssd_chunk_scan_fwd", "auto")
@register_impl("mamba.ssd_chunk_scan_fwd", "triton")
def _chunk_scan_triton(
    cb,
    x,
    dt,
    dA_cumsum,
    C,
    states,
    D=None,
    z=None,
    seq_idx=None,
    chunk_indices=None,
    chunk_offsets=None,
    initial_states=None,
    out=None,
):
    if out is not None and out.stride(-1) != 1:
        raise ValueError("Triton requires out to have unit last stride")
    if initial_states is not None:
        chunk_indices = chunk_indices.contiguous()
        chunk_offsets = chunk_offsets.contiguous()
    global _chunk_scan_triton_fn
    if _chunk_scan_triton_fn is None:
        from ...implementation.triton.mamba.ssd_chunk_scan import _chunk_scan_fwd

        _chunk_scan_triton_fn = _chunk_scan_fwd
    return _chunk_scan_triton_fn(
        cb,
        x,
        dt,
        dA_cumsum,
        C,
        states,
        D=D,
        z=z,
        seq_idx=seq_idx,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
        initial_states=initial_states,
        out=out,
    )


@register_impl(
    "mamba.ssd_chunk_scan_fwd",
    "torch_native",
)
def _chunk_scan_torch_native(
    cb,
    x,
    dt,
    dA_cumsum,
    C,
    states,
    D=None,
    z=None,
    seq_idx=None,
    chunk_indices=None,
    chunk_offsets=None,
    initial_states=None,
    out=None,
):
    global _chunk_scan_torch_native_fn
    if _chunk_scan_torch_native_fn is None:
        from ...implementation.torch_native.mamba.ssd_chunk_scan import _chunk_scan_fwd

        _chunk_scan_torch_native_fn = _chunk_scan_fwd
    return _chunk_scan_torch_native_fn(
        cb,
        x,
        dt,
        dA_cumsum,
        C,
        states,
        D=D,
        z=z,
        seq_idx=seq_idx,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
        initial_states=initial_states,
        out=out,
    )


@register_operator("mamba.ssd_chunk_scan_fwd")
def ssd_chunk_scan_fwd(
    cb,
    x,
    dt,
    dA_cumsum,
    C,
    states,
    D=None,
    z=None,
    seq_idx=None,
    chunk_indices=None,
    chunk_offsets=None,
    initial_states=None,
    out=None,
    *,
    impl="auto",
):
    """Chunked scan: inter-chunk C @ prev_state plus intra-chunk cb @ x.

    Follows the SGLang Triton baseline convention step 5 of the SSD
    prefill: writes ``out`` [batch, seqlen, nheads, headdim] in place and
    returns the pre-gate accumulator ``out_x`` when ``z`` is given.
    Packed warm prefill uses ``seq_idx`` and the pseudo-chunk metadata to
    select each request's ``initial_states`` row at its start. Packed cold
    prefill uses ``seq_idx`` to mask states across request boundaries.
    In dense prefill, ``states`` carries the state passing result.
    If seq_idx and chunk metadata are absent, initial_states is ignored.

    Args:
        cb (Tensor): FP32 [batch, nchunks, ngroups, chunk, chunk] C^T B
            blocks (seq-masked).
        x (Tensor): [batch, seqlen, nheads, headdim] input.
        dt, dA_cumsum (Tensor): [batch, nheads, nchunks, chunk_size] steps
            and cumulative decay.
        C (Tensor): [batch, seqlen, ngroups, dstate] SSM coefficients.
        states (Tensor): [batch, nchunks, nheads, headdim, dstate] chunk
            boundary states after the inter-chunk passing stage.
        D (Tensor, optional): [nheads] or [nheads, headdim] residual weights.
        z (Tensor, optional): SiLU gate with the same shape as x.
        seq_idx (Tensor, optional): [batch, seqlen] packed request IDs.
        chunk_indices, chunk_offsets (Tensor, optional): 1-D physical
            chunk indices and within-chunk offsets for packed warm starts.
        initial_states (Tensor, optional): [requests, nheads, headdim, dstate].
        out (Tensor): Preallocated output with the same shape as x.
        impl (str): "auto", "triton" or "torch_native". Default: "auto".
    """
    if x.ndim != 4 or C.ndim != 4 or C.shape[:2] != x.shape[:2]:
        raise ValueError("C and x must be 4-D with matching batch and length")
    batch, seqlen, heads, headdim = x.shape
    if not C.shape[2] or heads % C.shape[2]:
        raise ValueError("C groups must divide heads")
    if out is None or out.shape != x.shape:
        raise ValueError("out must be preallocated with the shape of x")
    if z is not None and z.shape != x.shape:
        raise ValueError("z must match x")
    if D is not None and D.shape not in ((heads,), (heads, headdim)):
        raise ValueError("D must be [heads] or [heads, headdim]")
    if seq_idx is not None and seq_idx.shape != (batch, seqlen):
        raise ValueError("seq_idx must match batch and length")
    if (chunk_indices is None) != (chunk_offsets is None) or (
        chunk_indices is not None
        and (chunk_indices.ndim != 1 or chunk_indices.shape != chunk_offsets.shape)
    ):
        raise ValueError("chunk_indices and chunk_offsets must be equal-length vectors")
    if seq_idx is None and chunk_indices is None:
        initial_states = None
    if initial_states is not None:
        if batch != 1 or seq_idx is None or chunk_offsets is None:
            raise ValueError(
                "packed initial_states require batch=1, seq_idx and chunk metadata"
            )
        if initial_states.shape[1:] != (heads, headdim, C.shape[3]):
            raise ValueError("initial_states must match heads, headdim and dstate")
    if dA_cumsum.shape != dt.shape:
        raise ValueError("dA_cumsum must match dt")
    if dt.ndim != 4 or dt.shape[:2] != (batch, heads):
        raise ValueError("dt must match input batch and heads")
    nchunks, chunk_size = dt.shape[2:]
    if chunk_size <= 0 or nchunks != (seqlen + chunk_size - 1) // chunk_size:
        raise ValueError("dt must cover the input sequence with physical chunks")
    if cb.shape != (batch, nchunks, C.shape[2], chunk_size, chunk_size):
        raise ValueError("cb has an invalid shape")
    if states.shape != (batch, nchunks, heads, headdim, C.shape[3]):
        raise ValueError("states has an invalid shape")
    x = _ensure_last_dim_contiguous(x)
    C = _ensure_last_dim_contiguous(C)
    z = _ensure_last_dim_contiguous(z) if z is not None else None
    D = _ensure_last_dim_contiguous(D) if D is not None else None
    return get_impl_by_name("mamba.ssd_chunk_scan_fwd", impl)(
        cb,
        x,
        dt,
        dA_cumsum,
        C,
        states,
        D=D,
        z=z,
        seq_idx=seq_idx,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
        initial_states=initial_states,
        out=out,
    )
