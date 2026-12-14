"""Public SSD chunk operator."""

import torch

from ..utils.registry import get_impl_by_name, register_impl, register_operator
from ._ssd_utils import _ensure_last_dim_contiguous

_chunk_state_triton_fn = None
_chunk_state_torch_native_fn = None


@register_impl("mamba.ssd_chunk_state_fwd", "auto")
@register_impl("mamba.ssd_chunk_state_fwd", "triton")
def _chunk_state_triton(
    B, x, dt, dA_cumsum, seq_idx=None, states=None, states_in_fp32=True
):
    if states is not None and states.stride(-1) != 1:
        raise ValueError("Triton requires states to have unit last stride")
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
    if x.ndim != 4 or B.ndim != 4 or B.shape[:2] != x.shape[:2]:
        raise ValueError("B and x must be 4-D with matching batch and length")
    batch, seqlen, heads, _ = x.shape
    if not B.shape[2] or heads % B.shape[2]:
        raise ValueError("B groups must divide heads")
    if dt.ndim != 4 or dt.shape[:2] != (batch, heads) or dA_cumsum.shape != dt.shape:
        raise ValueError("dt and dA_cumsum must match batch, heads and chunk layout")
    nchunks, chunk_size = dt.shape[2:]
    if chunk_size <= 0 or nchunks != (seqlen + chunk_size - 1) // chunk_size:
        raise ValueError("dt must cover the input sequence with physical chunks")
    if seq_idx is not None and seq_idx.shape != (batch, seqlen):
        raise ValueError("seq_idx must match batch and length")
    if states is not None:
        expected = (x.shape[0], dt.shape[2], x.shape[2], x.shape[3], B.shape[3])
        if (
            states.shape != expected
            or states.device != x.device
            or states.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        ):
            raise ValueError(
                "states must have the expected shape, device, and floating dtype"
            )
    return get_impl_by_name("mamba.ssd_chunk_state_fwd", impl)(
        _ensure_last_dim_contiguous(B),
        _ensure_last_dim_contiguous(x),
        dt,
        dA_cumsum,
        seq_idx=seq_idx,
        states=states,
        states_in_fp32=states_in_fp32,
    )
