"""Public SSD preprocessing operator."""

import torch

from ..utils.registry import get_impl_by_name, register_impl, register_operator

_state_passing_triton_fn = None
_state_passing_torch_native_fn = None


@register_impl("mamba.ssd_state_passing_fwd", "auto")
@register_impl("mamba.ssd_state_passing_fwd", "triton")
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


@register_impl("mamba.ssd_state_passing_fwd", "torch_native")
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
        from ...implementation.torch_native.mamba.ssd_state_passing import state_passing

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

    Packed warm prefill takes per-request ``initial_states``, ``seq_idx``, and
    optional ``chunk_offsets`` for SGLang API compatibility; both backends
    derive offsets from ``seq_idx``. Request IDs must be nondecreasing and
    index ``initial_states`` directly (gaps from empty requests are supported).
    With ``is_cont_batched=False``, the per-batch initial state is carried
    across the whole row.

    Args:
        states (torch.Tensor): Floating-point chunk state contributions of
            shape [B, C, H, D].
        dA_cumsum (torch.Tensor): FP32 cumulative decay of shape [B, H, C, K].
        initial_states (torch.Tensor, optional): Floating-point initial states
            of shape [B, H, D] (dense) or [R, H, D] (packed warm). Default: None.
        seq_idx (torch.Tensor, optional): Integer request IDs of shape [B, L]
            on ``states.device``. Default: None.
        chunk_size (int, optional): Physical chunk length K; inferred from
            ``dA_cumsum.shape[-1]`` when omitted. Default: None.
        out_dtype (torch.dtype, optional): Dtype for ``entry_states``; defaults
            to ``states.dtype``. Default: None.
        is_cont_batched (bool): Interpret ``initial_states`` per packed request
            instead of per batch row. Default: False.
        chunk_offsets (torch.Tensor, optional): Compatibility parameter; both
            backends derive offsets from ``seq_idx``. Default: None.
        impl (str): Backend implementation: "auto", "triton", or "torch_native".
            "auto" selects Triton. Default: "auto".

    Returns:
        tuple[torch.Tensor, torch.Tensor]: ``(entry_states, final_states)``,
            with shapes [B, C, H, D] (``out_dtype`` or ``states.dtype``) and
            [B, H, D] (FP32).
    """
    if states.ndim != 4 or dA_cumsum.ndim != 4:
        raise ValueError("states and dA_cumsum must be 4-D")
    batch, nchunks, nheads, dim = states.shape
    if chunk_size is None:
        chunk_size = dA_cumsum.shape[-1]
    if nchunks > 0 and chunk_size <= 0:
        raise ValueError("chunk_size must be positive for a nonempty scan")
    if dA_cumsum.shape != (batch, nheads, nchunks, chunk_size):
        raise ValueError("dA_cumsum must match batch, heads, chunks and chunk_size")
    if seq_idx is not None:
        if (
            seq_idx.ndim != 2
            or seq_idx.shape[0] != batch
            or seq_idx.device != states.device
        ):
            raise ValueError("seq_idx must be [batch, length] on the states device")
        try:
            torch.iinfo(seq_idx.dtype)
        except TypeError as exc:
            raise ValueError("seq_idx must have an integer dtype") from exc
        if seq_idx.is_quantized:
            raise ValueError("seq_idx must have an integer dtype")
        if nchunks and seq_idx.shape[1] <= (nchunks - 1) * chunk_size:
            raise ValueError("seq_idx must cover the start of the last chunk")
    if initial_states is not None:
        if initial_states.shape[1:] != (nheads, dim):
            raise ValueError("initial_states must match heads and state width")
        if is_cont_batched:
            if batch != 1 or seq_idx is None or not initial_states.shape[0]:
                raise ValueError(
                    "packed warm scans require batch=1, seq_idx and nonempty initial_states"
                )
        elif initial_states.shape[0] != batch:
            raise ValueError("initial_states must have one row per batch")

    return get_impl_by_name("mamba.ssd_state_passing_fwd", impl)(
        states,
        dA_cumsum,
        initial_states,
        seq_idx,
        chunk_size,
        out_dtype,
        is_cont_batched,
    )
