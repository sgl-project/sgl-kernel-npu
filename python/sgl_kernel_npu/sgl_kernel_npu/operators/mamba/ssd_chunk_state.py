"""Public SSD chunk state operators (prefill)."""

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_triton_fns = {}
_torch_native_fns = {}


def _ensure_last_dim_contiguous(tensor, name):
    """Alignment contract: the innermost dim must be unit-stride.

    Ascend vector loads need a provably contiguous innermost dim; the
    SGLang Triton baseline hit ADDR_MISALIGN otherwise. Layouts outside the
    contract are aligned here with an explicit copy (counted in the
    benchmark, matching the adapter-level fallback the requirements allow).
    """
    if tensor.stride(-1) != 1:
        return tensor.contiguous()
    return tensor


def _chunk_state_kwargs(B, x, dt, dA_cumsum, seq_idx, states, states_in_fp32):
    x = _ensure_last_dim_contiguous(x, "x")
    B = _ensure_last_dim_contiguous(B, "B")
    return dict(
        B=B,
        x=x,
        dt=dt,
        dA_cumsum=dA_cumsum,
        seq_idx=seq_idx,
        states=states,
        states_in_fp32=states_in_fp32,
    )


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
    cu_seqlens,
):
    x = _ensure_last_dim_contiguous(x, "x")
    C = _ensure_last_dim_contiguous(C, "C")
    if z is not None:
        z = _ensure_last_dim_contiguous(z, "z")
    if D is not None and D.stride(-1) != 1:
        D = D.contiguous()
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
        cu_seqlens=cu_seqlens,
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
    global _triton_fns
    if "state_fwd" not in _triton_fns:
        from ...implementation.triton.mamba.ssd_chunk_state import _chunk_state_fwd

        _triton_fns["state_fwd"] = _chunk_state_fwd
    return _triton_fns["state_fwd"](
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
    global _torch_native_fns
    if "state_fwd" not in _torch_native_fns:
        from ...implementation.torch_native.mamba.ssd_chunk_state import (
            _chunk_state_fwd,
        )

        _torch_native_fns["state_fwd"] = _chunk_state_fwd
    return _torch_native_fns["state_fwd"](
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

    Computes ``states[b, c, h] = sum_k x[b, cK+k, h] (B[b, cK+k, g(h)] k)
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
    return get_impl_by_name("mamba.ssd_chunk_state_fwd", impl)(
        **_chunk_state_kwargs(B, x, dt, dA_cumsum, seq_idx, states, states_in_fp32)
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
    global _triton_fns
    if "state_varlen" not in _triton_fns:
        from ...implementation.triton.mamba.ssd_chunk_state import chunk_state_varlen

        _triton_fns["state_varlen"] = chunk_state_varlen
    return _triton_fns["state_varlen"](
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
    global _torch_native_fns
    if "state_varlen" not in _torch_native_fns:
        from ...implementation.torch_native.mamba.ssd_chunk_state import (
            chunk_state_varlen,
        )

        _torch_native_fns["state_varlen"] = chunk_state_varlen
    return _torch_native_fns["state_varlen"](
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
        impl (str): "auto", "triton" or "torch_native". Default: "auto".
    """
    rebuild = get_impl_by_name("mamba.ssd_chunk_state_varlen", impl)
    B = _ensure_last_dim_contiguous(B, "B")
    x = _ensure_last_dim_contiguous(x, "x")
    return rebuild(B, x, dt, dA_cumsum, cu_seqlens, chunk_states, initial_states)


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
    cu_seqlens=None,
):
    if chunk_indices is not None:
        chunk_indices = chunk_indices.contiguous()
        chunk_offsets = chunk_offsets.contiguous()
    global _triton_fns
    if "scan_fwd" not in _triton_fns:
        from ...implementation.triton.mamba.ssd_chunk_scan import _chunk_scan_fwd

        _triton_fns["scan_fwd"] = _chunk_scan_fwd
    return _triton_fns["scan_fwd"](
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
        cu_seqlens=cu_seqlens,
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
    cu_seqlens=None,
):
    global _torch_native_fns
    if "scan_fwd" not in _torch_native_fns:
        from ...implementation.torch_native.mamba.ssd_chunk_state import _chunk_scan_fwd

        _torch_native_fns["scan_fwd"] = _chunk_scan_fwd
    return _torch_native_fns["scan_fwd"](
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
        cu_seqlens=cu_seqlens,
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
    cu_seqlens=None,
    *,
    impl="auto",
):
    """Chunked scan: inter-chunk C @ prev_state plus intra-chunk cb @ x.

    Follows the SGLang Triton baseline convention step 5 of the SSD
    prefill: writes ``out`` [batch, seqlen, nheads, headdim] in place and
    returns the pre-gate accumulator ``out_x`` when ``z`` is given.
    For a single packed row with pseudo-chunk metadata, ``cu_seqlens``
    identifies later request starts. They use the matching ``initial_states``
    row when provided, or skip the inter-chunk term for a cold start. Warm
    packed rows use ``seq_idx`` when ``cu_seqlens`` is omitted.

    Args:
        cb (Tensor): FP32 [batch, nchunks, ngroups, chunk, chunk] C^T B
            blocks (seq-masked).
        states (Tensor): [batch, nchunks, nheads, headdim, dstate] chunk
            boundary states after the inter-chunk passing stage.
        impl (str): "auto", "triton" or "torch_native". Default: "auto".
    """
    scan = get_impl_by_name("mamba.ssd_chunk_scan_fwd", impl)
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
    if initial_states is not None:
        if chunk_offsets is None:
            raise ValueError("initial_states requires packed chunk indices and offsets")
        if x.shape[0] != 1:
            raise ValueError("initial_states requires a single packed batch row")
        if cu_seqlens is None and seq_idx is None:
            raise ValueError("initial_states requires cu_seqlens or seq_idx")
    return scan(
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
            cu_seqlens,
        )
    )
