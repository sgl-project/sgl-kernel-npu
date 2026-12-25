"""Public selective state update."""

import torch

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


@register_impl("mamba.selective_state_update", "auto")
@register_impl("mamba.selective_state_update", "triton")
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
    intermediate_state_indices=None,
):
    if not 1 <= state.shape[-1] <= 128:
        raise ValueError("Triton supports dstate from 1 to 128")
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
    when the map is omitted. A padding slot starts from zero and leaves both
    pools untouched. Other slot indices must be valid. Active writable persistent
    slots and active writable snapshot slots must each be unique within a batch.
    Triton supports dstate from 1 to 128.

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
        retrieve_parent_token (Tensor, optional): Reserved for compatibility; must be None.
        intermediate_state_indices (Tensor, optional): [batch] pool row per
            batch row; defaults to the slot map. Indices must be valid.
        impl (str): Implementation selection: "auto", "triton" or
            "torch_native". Default: "auto".
    """
    update = get_impl_by_name("mamba.selective_state_update", impl)
    if out is None:
        raise ValueError("out must be preallocated")
    if retrieve_parent_token is not None:
        raise NotImplementedError("retrieve_parent_token is not supported")
    state, x, dt, A, B, C, D, z, dt_bias, out = _normalize(
        state, x, dt, A, B, C, D, z, dt_bias, out
    )
    if state.ndim != 4 or x.ndim != 4 or A.ndim != 3 or B.ndim != 4 or C.ndim != 4:
        raise ValueError("invalid normalized tensor dimensions")
    slots, heads, dim, dstate = state.shape
    batch, steps, xheads, xdim = x.shape
    if min(heads, dim, dstate) <= 0:
        raise ValueError("heads, dim and dstate must be positive")
    if D is not None and D.shape != (heads, dim):
        raise ValueError("D must be [heads, dim]")
    if dt_bias is not None and dt_bias.shape != (heads, dim):
        raise ValueError("dt_bias must be [heads, dim]")
    if z is not None and z.shape != x.shape:
        raise ValueError("z must match x")
    if state_batch_indices is not None:
        if state_batch_indices.shape != (batch,):
            raise ValueError("state_batch_indices must be [batch]")
        if state_batch_indices.dtype not in (torch.int32, torch.int64):
            raise TypeError("state_batch_indices must have dtype int32 or int64")
    if intermediate_state_indices is not None:
        if intermediate_state_indices.shape != (batch,):
            raise ValueError("intermediate_state_indices must be [batch]")
        if intermediate_state_indices.dtype not in (torch.int32, torch.int64):
            raise TypeError("intermediate_state_indices must have dtype int32 or int64")
    if (heads, dim) != (xheads, xdim) or A.shape != (heads, dim, dstate):
        raise ValueError("state, x and A dimensions must match")
    if dt.shape != x.shape or out.shape != x.shape:
        raise ValueError("dt and out must match x")
    if (
        B.shape != C.shape
        or B.shape[:2] != (batch, steps)
        or B.shape[-1] != dstate
        or B.shape[2] == 0
        or heads % B.shape[2] != 0
    ):
        raise ValueError("B and C dimensions must match state and x")
    if steps and state_batch_indices is None and slots < batch:
        raise ValueError("state pool must have at least batch slots")
    if intermediate_states_buffer is not None:
        pool = intermediate_states_buffer
        if state_batch_indices is None:
            raise ValueError("snapshot pool requires state_batch_indices")
        if (
            pool.ndim != 5
            or not pool.is_contiguous()
            or pool.shape[2:] != (heads, dim, dstate)
            or pool.device != state.device
        ):
            raise ValueError(
                "snapshot pool must be contiguous and match state dimensions and device"
            )
        if cache_steps is None or cache_steps != pool.shape[1] or steps > cache_steps:
            raise ValueError(
                "cache_steps must match snapshot capacity and cover all steps"
            )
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
        intermediate_state_indices=intermediate_state_indices,
    )
