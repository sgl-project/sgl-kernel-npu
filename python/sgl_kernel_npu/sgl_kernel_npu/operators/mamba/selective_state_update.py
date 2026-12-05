"""Public selective state update."""

import torch

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_triton_fn = None
_torch_native_fn = None


def _with_head_and_step_axes(tensor):
    """Add omitted head/group and single-step axes as views."""
    if tensor is None:
        return None
    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(1)
    return tensor.unsqueeze(1) if tensor.ndim == 3 else tensor


def _normalize(state, x, dt, A, B, C, D, z, dt_bias, out):
    """Expand omitted axes without copying data or changing existing strides."""
    state = state.unsqueeze(1) if state.ndim == 3 else state
    A = A.unsqueeze(0) if A.ndim == 2 else A
    D = D.unsqueeze(0) if D is not None and D.ndim == 1 else D
    dt_bias = (
        dt_bias.unsqueeze(0) if dt_bias is not None and dt_bias.ndim == 1 else dt_bias
    )
    x, dt, B, C, z, out = map(_with_head_and_step_axes, (x, dt, B, C, z, out))
    return state, x, dt, A, B, C, D, z, dt_bias, out


def _validate(
    state,
    x,
    dt,
    A,
    B,
    C,
    D,
    z,
    dt_bias,
    out,
    state_batch_indices,
    intermediate_states_buffer,
    cache_steps,
    intermediate_state_indices,
    retrieve_parent_token,
):
    if x.ndim != 4:
        raise ValueError("x must normalize to [batch, T, nheads, dim]")
    batch, T, nheads, dim = x.shape
    if state.ndim != 4 or state.shape[1:3] != (nheads, dim):
        raise ValueError(
            "state must be [slots, nheads, dim, dstate] after normalization"
        )
    dstate = state.shape[-1]
    if min(nheads, dim, dstate) <= 0:
        raise ValueError("nheads, dim and dstate must be positive")
    if dt.shape != x.shape:
        raise ValueError("dt must match x")
    if A.shape != (nheads, dim, dstate):
        raise ValueError(f"A must be [{nheads}, {dim}, {dstate}]")
    if B.ndim != 4 or B.shape[:2] != (batch, T) or B.shape[-1] != dstate:
        raise ValueError(f"B must be [{batch}, {T}, ngroups, {dstate}]")
    ngroups = B.shape[2]
    if ngroups == 0 or nheads % ngroups:
        raise ValueError("ngroups must be positive and divide nheads")
    if C.shape != B.shape:
        raise ValueError("C must match B")
    if D is not None and D.shape != (nheads, dim):
        raise ValueError(f"D must be [{nheads}, {dim}]")
    if z is not None and z.shape != x.shape:
        raise ValueError("z must match x")
    if dt_bias is not None and dt_bias.shape != (nheads, dim):
        raise ValueError(f"dt_bias must be [{nheads}, {dim}]")
    if out.shape != x.shape:
        raise ValueError("out must be preallocated with x's shape")
    if out.device != state.device:
        raise ValueError("out must be on the same device as state")
    if state_batch_indices is None and state.shape[0] < batch:
        raise ValueError("state must have at least batch slots without a slot map")

    if retrieve_parent_token is not None and (
        intermediate_states_buffer is None or state_batch_indices is None
    ):
        raise ValueError(
            "retrieve_parent_token requires intermediate_states_buffer "
            "and state_batch_indices"
        )
    for name, indices, shape, layout in (
        ("state_batch_indices", state_batch_indices, (batch,), "[batch]"),
        ("intermediate_state_indices", intermediate_state_indices, (batch,), "[batch]"),
        ("retrieve_parent_token", retrieve_parent_token, (batch, T), "[batch, T]"),
    ):
        if indices is None:
            continue
        if indices.shape != shape:
            raise ValueError(f"{name} must have shape {layout}")
        if indices.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"{name} must have dtype int32 or int64")
        if indices.device != state.device:
            raise ValueError(f"{name} must be on the same device as state")

    if intermediate_states_buffer is not None:
        if intermediate_states_buffer.device != state.device:
            raise ValueError(
                "intermediate_states_buffer must be on the same device as state"
            )
        if not intermediate_states_buffer.is_floating_point():
            raise ValueError(
                "intermediate_states_buffer must have a floating-point dtype"
            )
        if not isinstance(cache_steps, int) or isinstance(cache_steps, bool):
            raise ValueError("cache_steps must be an integer when the pool is provided")
        if cache_steps < T:
            raise ValueError("the pool must hold at least T steps")
        if intermediate_states_buffer.shape[1:] != (cache_steps, nheads, dim, dstate):
            raise ValueError(
                "intermediate_states_buffer must be [slots, cache_steps, "
                f"{nheads}, {dim}, {dstate}], got {tuple(intermediate_states_buffer.shape)}"
            )
        if intermediate_states_buffer.stride(-1) != 1 or any(
            intermediate_states_buffer.stride(i + 1)
            * intermediate_states_buffer.shape[i + 1]
            != intermediate_states_buffer.stride(i)
            for i in range(4)
        ):
            raise ValueError("intermediate_states_buffer must be contiguous")


@register_impl(
    "mamba.selective_state_update", "auto", supported_generations={Generation.ARCH22}
)
@register_impl(
    "mamba.selective_state_update", "triton", supported_generations={Generation.ARCH22}
)
def _triton_impl(
    state,
    x,
    dt,
    A,
    B,
    C,
    D=None,
    z=None,
    dt_bias=None,
    dt_softplus=False,
    state_batch_indices=None,
    pad_slot_id=-1,
    out=None,
    disable_state_update=False,
    intermediate_states_buffer=None,
    cache_steps=None,
    retrieve_parent_token=None,
    intermediate_state_indices=None,
):
    if retrieve_parent_token is not None:
        # EAGLE tree drafts are out of scope for the Ascend port; the SGLang
        # adapter falls back to its Triton backend for this path.
        raise NotImplementedError(
            "retrieve_parent_token (EAGLE tree drafts) is not supported by the "
            "Ascend Triton implementation; use impl='torch_native' or the "
            "SGLang Triton backend."
        )
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.mamba.selective_state_update import (
            selective_state_update,
        )

        _triton_fn = selective_state_update
    return _triton_fn(
        state,
        x,
        dt,
        A,
        B,
        C,
        D=D,
        z=z,
        dt_bias=dt_bias,
        dt_softplus=dt_softplus,
        state_batch_indices=state_batch_indices,
        pad_slot_id=pad_slot_id,
        out=out,
        disable_state_update=disable_state_update,
        intermediate_states_buffer=intermediate_states_buffer,
        cache_steps=cache_steps,
        intermediate_state_indices=intermediate_state_indices,
    )


@register_impl(
    "mamba.selective_state_update",
    "torch_native",
    supported_generations={Generation.ARCH22},
)
def _torch_native_impl(
    state,
    x,
    dt,
    A,
    B,
    C,
    D=None,
    z=None,
    dt_bias=None,
    dt_softplus=False,
    state_batch_indices=None,
    pad_slot_id=-1,
    out=None,
    disable_state_update=False,
    intermediate_states_buffer=None,
    cache_steps=None,
    retrieve_parent_token=None,
    intermediate_state_indices=None,
):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.mamba.selective_state_update import (
            selective_state_update,
        )

        _torch_native_fn = selective_state_update
    return _torch_native_fn(
        state,
        x,
        dt,
        A,
        B,
        C,
        D=D,
        z=z,
        dt_bias=dt_bias,
        dt_softplus=dt_softplus,
        state_batch_indices=state_batch_indices,
        pad_slot_id=pad_slot_id,
        out=out,
        disable_state_update=disable_state_update,
        intermediate_states_buffer=intermediate_states_buffer,
        cache_steps=cache_steps,
        retrieve_parent_token=retrieve_parent_token,
        intermediate_state_indices=intermediate_state_indices,
    )


@register_operator("mamba.selective_state_update")
def selective_state_update(
    state,
    x,
    dt,
    A,
    B,
    C,
    D=None,
    z=None,
    dt_bias=None,
    dt_softplus=False,
    state_batch_indices=None,
    pad_slot_id=-1,
    out=None,
    disable_state_update=False,
    intermediate_states_buffer=None,
    cache_steps=None,
    retrieve_parent_token=None,
    intermediate_state_indices=None,
    *,
    impl="auto",
):
    """Single- and multi-step selective state update on a persistent slot pool.

    Computes, in FP32 on device, ``s <- s * exp(A * dt) + x * dt * B`` and
    ``out = (s * C).sum(-1) [+ x * D] [* silu(z)]`` per step, updating the
    persistent state in place and writing ``out`` in its own dtype. The state
    pool is addressed through ``state_batch_indices``, or by batch row
    when the map is omitted. A padding or out-of-range state slot starts
    from zero and leaves both pools untouched.

    Args:
        state (Tensor): Floating [slots, nheads, dim, dstate] (or 3-D
            [batch, dim, dstate]) persistent pool, updated in place.
        x (Tensor): Floating [batch, dim], [batch, nheads, dim] or
            [batch, T, nheads, dim] inputs.
        dt (Tensor): Same shape family as x.
        A (Tensor): FP32 [nheads, dim, dstate]; zero-stride expanded views
            are supported and take the scalar fast path.
        B/C (Tensor): [batch, T, ngroups, dstate] (or lower-D forms); heads
            share a group via ``h // (nheads // ngroups)``.
        D (Tensor, optional): [nheads, dim] skip connection.
        z (Tensor, optional): Same shape as x; SiLU gate.
        dt_bias (Tensor, optional): [nheads, dim] added to dt before the
            optional softplus.
        dt_softplus (bool): Apply softplus to dt. Default: False.
        state_batch_indices (Tensor, optional): [batch] slot per row.
        pad_slot_id (int): Slot id marking graph-padding rows. Default: -1.
        out (Tensor): Preallocated output, x's shape, updated in place.
            Default: Required.
        disable_state_update (bool): Keep the persistent state untouched
            (speculative verify). Default: False.
        intermediate_states_buffer (Tensor, optional): [slots, cache_steps,
            nheads, dim, dstate] contiguous pool for per-step snapshots.
        cache_steps (int, optional): Step capacity of the pool; required
            when the pool is given.
        retrieve_parent_token (Tensor, optional): int32/int64 [batch, T]
            parent-step indices for the torch_native tree reference. Requires
            the snapshot pool and persistent slot map.
        intermediate_state_indices (Tensor, optional): [batch] pool row per
            batch row; defaults to the slot map. Values outside the pool
            skip the snapshot for that row.
        impl (str): Implementation selection: "auto", "triton" or
            "torch_native". Default: "auto".
    """
    update = get_impl_by_name("mamba.selective_state_update", impl)
    if out is None:
        raise ValueError("out must be a preallocated tensor")
    state, x, dt, A, B, C, D, z, dt_bias, out = _normalize(
        state, x, dt, A, B, C, D, z, dt_bias, out
    )
    _validate(
        state,
        x,
        dt,
        A,
        B,
        C,
        D,
        z,
        dt_bias,
        out,
        state_batch_indices,
        intermediate_states_buffer,
        cache_steps,
        intermediate_state_indices,
        # Triton reports unsupported tree mode in its backend.
        retrieve_parent_token if update is _torch_native_impl else None,
    )
    if retrieve_parent_token is None or update is _torch_native_impl:
        if intermediate_states_buffer is not None and state_batch_indices is None:
            raise ValueError("intermediate_states_buffer requires state_batch_indices")
        if x.shape[0] == 0 or x.shape[1] == 0:
            return None
    return update(
        state,
        x,
        dt,
        A,
        B,
        C,
        D=D,
        z=z,
        dt_bias=dt_bias,
        dt_softplus=dt_softplus,
        state_batch_indices=state_batch_indices,
        pad_slot_id=pad_slot_id,
        out=out,
        disable_state_update=disable_state_update,
        intermediate_states_buffer=intermediate_states_buffer,
        cache_steps=cache_steps,
        retrieve_parent_token=retrieve_parent_token,
        intermediate_state_indices=intermediate_state_indices,
    )
