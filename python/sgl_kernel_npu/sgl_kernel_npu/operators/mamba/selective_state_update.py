"""Public selective state update."""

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
    retrieve_parent_token=None,
    intermediate_state_indices=None,
):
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
    pools untouched. Other slot indices must be valid.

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
    assert out is not None, "out must be preallocated"
    if retrieve_parent_token is not None:
        raise NotImplementedError("retrieve_parent_token is not supported")
    state, x, dt, A, B, C, D, z, dt_bias, out = _normalize(
        state, x, dt, A, B, C, D, z, dt_bias, out
    )
    assert dt.shape == x.shape and out.shape == x.shape
    assert C.shape == B.shape and x.shape[2] % B.shape[2] == 0
    assert intermediate_states_buffer is None or state_batch_indices is not None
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
