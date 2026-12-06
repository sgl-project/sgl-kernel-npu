"""Public SSD chunk state operators (prefill)."""

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_chunk_state_triton_fn = None
_chunk_state_torch_native_fn = None
_chunk_state_varlen_triton_fn = None
_chunk_state_varlen_torch_native_fn = None
_chunk_scan_triton_fn = None
_chunk_scan_torch_native_fn = None


def _ensure_last_dim_contiguous(tensor):
    """Materialize unit-stride features for Ascend vector loads."""
    if tensor.stride(-1) != 1:
        return tensor.contiguous()
    return tensor


def _chunk_scan_kwargs(
    cb,
    x,
    dt,
    dA_cumsum,
    C,
    states,
    D,
    z,
    seq_idx,
    chunk_indices,
    chunk_offsets,
    initial_states,
    out,
):
    x = _ensure_last_dim_contiguous(x)
    C = _ensure_last_dim_contiguous(C)
    if z is not None:
        z = _ensure_last_dim_contiguous(z)
    if D is not None:
        D = _ensure_last_dim_contiguous(D)
    return dict(
        cb=cb,
        x=x,
        dt=dt,
        dA_cumsum=dA_cumsum,
        C=C,
        states=states,
        D=D,
        z=z,
        seq_idx=seq_idx,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
        initial_states=initial_states,
        out=out,
    )


@register_impl(
    "mamba.ssd_chunk_state_fwd", "auto", supported_generations={Generation.ARCH22}
)
@register_impl(
    "mamba.ssd_chunk_state_fwd", "triton", supported_generations={Generation.ARCH22}
)
def _chunk_state_triton(
    B, x, dt, dA_cumsum, seq_idx=None, states=None, states_in_fp32=True
):
    global _chunk_state_triton_fn
    if _chunk_state_triton_fn is None:
        from ...implementation.triton.mamba.ssd_chunk_state import _chunk_state_fwd

        _chunk_state_triton_fn = _chunk_state_fwd
    return _chunk_state_triton_fn(
        B,
        x,
        dt,
        dA_cumsum,
        seq_idx=seq_idx,
        states=states,
        states_in_fp32=states_in_fp32,
    )


@register_impl(
    "mamba.ssd_chunk_state_fwd",
    "torch_native",
    supported_generations={Generation.ARCH22},
)
def _chunk_state_torch_native(
    B, x, dt, dA_cumsum, seq_idx=None, states=None, states_in_fp32=True
):
    global _chunk_state_torch_native_fn
    if _chunk_state_torch_native_fn is None:
        from ...implementation.torch_native.mamba.ssd_chunk_state import (
            _chunk_state_fwd,
        )

        _chunk_state_torch_native_fn = _chunk_state_fwd
    return _chunk_state_torch_native_fn(
        B,
        x,
        dt,
        dA_cumsum,
        seq_idx=seq_idx,
        states=states,
        states_in_fp32=states_in_fp32,
    )


@register_operator("mamba.ssd_chunk_state_fwd")
def ssd_chunk_state_fwd(
    B,
    x,
    dt,
    dA_cumsum,
    seq_idx=None,
    states=None,
    states_in_fp32=True,
    *,
    impl="auto",
):
    """Per-chunk SSM states of the SSD decomposition (prefill step 2).

    Computes ``states[b, c, h] = sum_k x[b, cK+k, h] ⊗ B[b, cK+k, g(h)]
    * exp(dA_last - dA_k) dt_k`` in FP32 on device, with ``seq_idx`` masking
    tokens that do not belong to the request owning the chunk tail.

    Args:
        B (Tensor): [batch, seqlen, ngroups, dstate] SSM coefficients.
        x (Tensor): [batch, seqlen, nheads, headdim] inputs.
        dt (Tensor): FP32 [batch, nheads, nchunks, chunk_size] per-chunk dt.
        dA_cumsum (Tensor): FP32 [batch, nheads, nchunks, chunk_size]
            cumulative A*dt within each chunk.
        seq_idx (Tensor, optional): [batch, seqlen] request id per token
            for packed rows.
        states (Tensor, optional): Preallocated [batch, nchunks, nheads,
            headdim, dstate] output. Default: allocated FP32.
        states_in_fp32 (bool): dtype of the allocated states. Default: True.
        impl (str): "auto", "triton" or "torch_native". Default: "auto".
    """
    batch, seqlen, nheads, headdim = x.shape
    _, _, ngroups, dstate = B.shape
    _, _, nchunks, chunk_size = dt.shape
    if B.shape[:2] != (batch, seqlen) or ngroups == 0 or nheads % ngroups:
        raise ValueError(
            "B must match x in batch and sequence, with groups dividing heads"
        )
    if (
        chunk_size <= 0
        or nchunks != (seqlen + chunk_size - 1) // chunk_size
        or dt.shape[:2] != (batch, nheads)
        or dA_cumsum.shape != dt.shape
    ):
        raise ValueError(
            "dt and dA_cumsum must match the input batch, heads and chunks"
        )
    if seq_idx is not None and seq_idx.shape != (batch, seqlen):
        raise ValueError("seq_idx must be [batch, seqlen]")
    if states is not None:
        if states.shape != (batch, nchunks, nheads, headdim, dstate):
            raise ValueError("states must be [batch, nchunks, nheads, headdim, dstate]")
        if states.device != x.device:
            raise ValueError("states must be on the same device as x")
    return get_impl_by_name("mamba.ssd_chunk_state_fwd", impl)(
        _ensure_last_dim_contiguous(B),
        _ensure_last_dim_contiguous(x),
        dt,
        dA_cumsum,
        seq_idx=seq_idx,
        states=states,
        states_in_fp32=states_in_fp32,
    )


@register_impl(
    "mamba.ssd_chunk_state_varlen", "auto", supported_generations={Generation.ARCH22}
)
@register_impl(
    "mamba.ssd_chunk_state_varlen", "triton", supported_generations={Generation.ARCH22}
)
def _chunk_state_varlen_triton(
    B, x, dt, dA_cumsum, cu_seqlens, chunk_states, initial_states=None
):
    global _chunk_state_varlen_triton_fn
    if _chunk_state_varlen_triton_fn is None:
        from ...implementation.triton.mamba.ssd_chunk_state import chunk_state_varlen

        _chunk_state_varlen_triton_fn = chunk_state_varlen
    return _chunk_state_varlen_triton_fn(
        B, x, dt, dA_cumsum, cu_seqlens, chunk_states, initial_states=initial_states
    )


@register_impl(
    "mamba.ssd_chunk_state_varlen",
    "torch_native",
    supported_generations={Generation.ARCH22},
)
def _chunk_state_varlen_torch_native(
    B, x, dt, dA_cumsum, cu_seqlens, chunk_states, initial_states=None
):
    global _chunk_state_varlen_torch_native_fn
    if _chunk_state_varlen_torch_native_fn is None:
        from ...implementation.torch_native.mamba.ssd_chunk_state import (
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
    cu_seqlens bounds. Empty, reversed, or out-of-range intervals return
    zero states, including the spacer rows between tracking points.

    Args:
        B (Tensor): [total, ngroups, dstate] SSM coefficients.
        x (Tensor): [total, nheads, headdim] input.
        dt, dA_cumsum (Tensor): [nheads, nchunks, chunk_size] steps and decay.
        cu_seqlens (Tensor): [R+1] prefix sum or tracking interval boundaries.
        chunk_states (Tensor): [nchunks, nheads, headdim, dstate] entry states.
        initial_states (Tensor, optional): [R, nheads, headdim, dstate].
        impl (str): "auto", "triton" or "torch_native". Default: "auto".
    """
    seqlen, nheads, headdim = x.shape
    _, ngroups, dstate = B.shape
    _, nchunks, chunk_size = dt.shape
    if B.shape[0] != seqlen or ngroups == 0 or nheads % ngroups:
        raise ValueError(
            "B must match x in sequence length, with groups dividing heads"
        )
    if (
        chunk_size <= 0
        or nchunks != (seqlen + chunk_size - 1) // chunk_size
        or dt.shape[0] != nheads
        or dA_cumsum.shape != dt.shape
    ):
        raise ValueError("dt and dA_cumsum must match the input heads and chunks")
    if chunk_states.shape != (nchunks, nheads, headdim, dstate):
        raise ValueError("chunk_states must be [nchunks, nheads, headdim, dstate]")
    if cu_seqlens.ndim != 1 or cu_seqlens.numel() == 0:
        raise ValueError("cu_seqlens must be a nonempty 1-D tensor")
    if initial_states is not None and initial_states.shape != (
        cu_seqlens.numel() - 1,
        nheads,
        headdim,
        dstate,
    ):
        raise ValueError("initial_states must be [requests, nheads, headdim, dstate]")
    return get_impl_by_name("mamba.ssd_chunk_state_varlen", impl)(
        _ensure_last_dim_contiguous(B),
        _ensure_last_dim_contiguous(x),
        dt,
        dA_cumsum,
        cu_seqlens,
        chunk_states,
        initial_states,
    )


@register_impl(
    "mamba.ssd_chunk_scan_fwd", "auto", supported_generations={Generation.ARCH22}
)
@register_impl(
    "mamba.ssd_chunk_scan_fwd", "triton", supported_generations={Generation.ARCH22}
)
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
    supported_generations={Generation.ARCH22},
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
        from ...implementation.torch_native.mamba.ssd_chunk_state import _chunk_scan_fwd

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
    if out is None:
        raise ValueError("out must be a preallocated tensor")
    if out.shape != x.shape:
        raise ValueError("out shape must match x")
    if out.device != x.device:
        raise ValueError("out must be on the same device as x")
    if (chunk_indices is None) != (chunk_offsets is None):
        raise ValueError("chunk_indices and chunk_offsets must be provided together")
    if chunk_indices is not None and (
        chunk_indices.ndim != 1 or chunk_indices.shape != chunk_offsets.shape
    ):
        raise ValueError("chunk_indices and chunk_offsets must be matching 1-D tensors")
    if seq_idx is None and chunk_indices is None:
        # Dense warm prefill already incorporated the initial state in states.
        initial_states = None
    if initial_states is not None:
        if chunk_offsets is None:
            raise ValueError("initial_states requires packed chunk indices and offsets")
        if x.shape[0] != 1:
            raise ValueError("initial_states requires a single packed batch row")
        if seq_idx is None:
            raise ValueError("packed initial_states requires seq_idx")
    batch, seqlen, nheads, headdim = x.shape
    _, _, ngroups, dstate = C.shape
    _, _, nchunks, chunk_size = dt.shape
    if C.shape[:2] != (batch, seqlen) or ngroups == 0 or nheads % ngroups:
        raise ValueError(
            "C must match x in batch and sequence, with groups dividing heads"
        )
    if (
        chunk_size <= 0
        or nchunks != (seqlen + chunk_size - 1) // chunk_size
        or dt.shape[:2] != (batch, nheads)
        or dA_cumsum.shape != dt.shape
    ):
        raise ValueError(
            "dt and dA_cumsum must match the input batch, heads and chunks"
        )
    if cb.shape != (batch, nchunks, ngroups, chunk_size, chunk_size):
        raise ValueError("cb must be [batch, nchunks, ngroups, chunk_size, chunk_size]")
    if states.shape != (batch, nchunks, nheads, headdim, dstate):
        raise ValueError("states must be [batch, nchunks, nheads, headdim, dstate]")
    if D is not None and D.shape not in ((nheads,), (nheads, headdim)):
        raise ValueError("D must be [nheads] or [nheads, headdim]")
    if z is not None and z.shape != x.shape:
        raise ValueError("z shape must match x")
    if seq_idx is not None and seq_idx.shape != (batch, seqlen):
        raise ValueError("seq_idx must be [batch, seqlen]")
    if initial_states is not None and seqlen and chunk_offsets.numel() == 0:
        raise ValueError("nonempty packed scan requires chunk indices and offsets")
    if initial_states is not None and (
        initial_states.ndim != 4
        or initial_states.shape[1:] != (nheads, headdim, dstate)
    ):
        raise ValueError("initial_states must be [requests, nheads, headdim, dstate]")
    return get_impl_by_name("mamba.ssd_chunk_scan_fwd", impl)(
        **_chunk_scan_kwargs(
            cb,
            x,
            dt,
            dA_cumsum,
            C,
            states,
            D,
            z,
            seq_idx,
            chunk_indices,
            chunk_offsets,
            initial_states,
            out,
        )
    )
