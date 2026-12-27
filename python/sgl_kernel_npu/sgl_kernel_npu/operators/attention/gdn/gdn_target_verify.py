"""Public GDN target verify operator."""

from ...utils.registry import get_impl_by_name, register_impl, register_operator

_triton_fn = None
_torch_native_fn = None


@register_impl("attention.gdn.gdn_target_verify", "auto")
@register_impl("attention.gdn.gdn_target_verify", "triton")
def _triton_impl(
    *,
    A_log,
    dt_bias,
    q,
    k,
    v,
    a,
    b,
    initial_state_source,
    initial_state_indices,
    intermediate_states_buffer,
    intermediate_state_indices,
    cache_steps,
    scale=None,
    use_qk_l2norm=True,
    l2norm_eps=1e-6,
    gates_are_preactivated=None,
    z=None,
    norm_weight=None,
    norm_eps=1e-6,
    gate_act="silu",
):
    global _triton_fn
    if _triton_fn is None:
        from ....implementation.triton.attention.gdn.gdn_target_verify import (
            gdn_target_verify,
        )

        _triton_fn = gdn_target_verify
    return _triton_fn(
        A_log=A_log,
        dt_bias=dt_bias,
        q=q,
        k=k,
        v=v,
        a=a,
        b=b,
        initial_state_source=initial_state_source,
        initial_state_indices=initial_state_indices,
        intermediate_states_buffer=intermediate_states_buffer,
        intermediate_state_indices=intermediate_state_indices,
        cache_steps=cache_steps,
        scale=scale,
        use_qk_l2norm=use_qk_l2norm,
        l2norm_eps=l2norm_eps,
        gates_are_preactivated=gates_are_preactivated,
        z=z,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        gate_act=gate_act,
    )


@register_impl("attention.gdn.gdn_target_verify", "torch_native")
def _torch_native_impl(
    *,
    A_log,
    dt_bias,
    q,
    k,
    v,
    a,
    b,
    initial_state_source,
    initial_state_indices,
    intermediate_states_buffer,
    intermediate_state_indices,
    cache_steps,
    scale=None,
    use_qk_l2norm=True,
    l2norm_eps=1e-6,
    gates_are_preactivated=None,
    z=None,
    norm_weight=None,
    norm_eps=1e-6,
    gate_act="silu",
):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ....implementation.torch_native.attention.gdn.gdn_target_verify import (
            gdn_target_verify,
        )

        _torch_native_fn = gdn_target_verify
    return _torch_native_fn(
        A_log=A_log,
        dt_bias=dt_bias,
        q=q,
        k=k,
        v=v,
        a=a,
        b=b,
        initial_state_source=initial_state_source,
        initial_state_indices=initial_state_indices,
        intermediate_states_buffer=intermediate_states_buffer,
        intermediate_state_indices=intermediate_state_indices,
        cache_steps=cache_steps,
        scale=scale,
        use_qk_l2norm=use_qk_l2norm,
        l2norm_eps=l2norm_eps,
        gates_are_preactivated=gates_are_preactivated,
        z=z,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        gate_act=gate_act,
    )


@register_operator("attention.gdn.gdn_target_verify")
def gdn_target_verify(
    *,
    A_log=None,
    dt_bias=None,
    q,
    k,
    v,
    a,
    b,
    initial_state_source,
    initial_state_indices,
    intermediate_states_buffer,
    intermediate_state_indices,
    cache_steps,
    scale=None,
    use_qk_l2norm=True,
    l2norm_eps=1e-6,
    gates_are_preactivated=None,
    z=None,
    norm_weight=None,
    norm_eps=1e-6,
    gate_act="silu",
    impl="auto",
):
    """Runs fixed-width Gated DeltaNet (GDN) speculative verification with per-step state snapshots and optional fused gated RMSNorm.

    Normalizes Q/K (optional), decays the recurrent FP32 state per value head, applies the gated delta rule update, projects each updated state onto Q, and optionally applies fused gated RMSNorm with either ``silu`` or ``sigmoid`` activation. Initial states are read-only; per-step snapshots are written to caller-selected scratch slots (supporting zero-copy ping-pong commit), negative source indices select zero state, and negative destination indices skip snapshot writes.

    Args:
        A_log (Tensor or None): Floating [Hv] (or equivalent singleton-expanded shape) decay weights; required when ``gates_are_preactivated`` is False. Default: None.
        dt_bias (Tensor or None): Floating [Hv] gate bias; required when ``gates_are_preactivated`` is False. Default: None.
        q (Tensor): Floating [1,tokens,Hq,K] queries; strided packed views supported. Default: Required.
        k (Tensor): Floating [1,tokens,Hk,K] keys; strided packed views supported. Default: Required.
        v (Tensor): Floating [1,tokens,Hv,V] values; Hv divisible by Hq and Hk. Default: Required.
        a (Tensor): Floating [tokens,Hv] (or [1,tokens,Hv]) decay gate inputs. Default: Required.
        b (Tensor): Floating [tokens,Hv] (or [1,tokens,Hv]) beta gate inputs. Default: Required.
        initial_state_source (Tensor): Read-only FP32/BF16/FP16 [pool,Hv,V,K] initial states; strided V/K supported. Default: Required.
        initial_state_indices (Tensor): INT32/INT64 [batch] source slots; negative selects zero state. Default: Required.
        intermediate_states_buffer (Tensor): Writable [scratch,cache_steps,Hv,V,K] snapshot buffer, same dtype as ``initial_state_source`` and non-aliasing. Default: Required.
        intermediate_state_indices (Tensor): INT32/INT64 [batch] destination slots; negative skips writes. Default: Required.
        cache_steps (int): Positive steps per request; ``tokens`` must be divisible by it. Default: Required.
        scale (float or None): Query scaling; defaults to ``K**-0.5`` and must be positive. Default: None.
        use_qk_l2norm (bool): Whether to apply L2 normalization to Q and K in-kernel. Default: True.
        l2norm_eps (float): Epsilon for Q/K L2 normalization. Default: 1e-6.
        gates_are_preactivated (bool or None): True means ``a`` is log-decay and ``b`` is sigmoid output; None infers True when both ``a`` and ``b`` have leading singleton dimensions. Default: None.
        z (Tensor or None): Optional [1,tokens,Hv,V] gate tensor enabling fused gated RMSNorm. Default: None.
        norm_weight (Tensor or None): Optional [V] RMSNorm weight; must be provided iff ``z`` is provided. Default: None.
        norm_eps (float): Epsilon for fused gated RMSNorm. Default: 1e-6.
        gate_act (str): Gate activation for fused gated RMSNorm: ``"silu"`` or ``"sigmoid"``. Default: ``"silu"``.
        impl (str): ``auto`` selects ``triton``; explicit backend selection. Default: ``"auto"``.

    Returns:
        Tensor of shape [1,tokens,Hv,V] with the same dtype and device as ``v``; updates ``intermediate_states_buffer`` in place.
    """
    return get_impl_by_name("attention.gdn.gdn_target_verify", impl)(
        A_log=A_log,
        dt_bias=dt_bias,
        q=q,
        k=k,
        v=v,
        a=a,
        b=b,
        initial_state_source=initial_state_source,
        initial_state_indices=initial_state_indices,
        intermediate_states_buffer=intermediate_states_buffer,
        intermediate_state_indices=intermediate_state_indices,
        cache_steps=cache_steps,
        scale=scale,
        use_qk_l2norm=use_qk_l2norm,
        l2norm_eps=l2norm_eps,
        gates_are_preactivated=gates_are_preactivated,
        z=z,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        gate_act=gate_act,
    )
