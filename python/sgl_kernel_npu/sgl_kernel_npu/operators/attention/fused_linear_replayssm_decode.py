"""Public ReplaySSM buffered output-only linear-attention decode operator."""

import torch

from ..utils.registry import get_impl_by_name, register_impl, register_operator

_IMPL_NAME = "attention.fused_linear_replayssm_decode"

_triton_fn = None
_torch_native_fn = None


def _can_use_ascendc(
    mixed_qkv,
    a,
    b,
    A_log,
    dt_bias,
    initial_state,
    d_cache,
    k_cache,
    g_cache,
    out,
    ssm_state_indices,
    write_pos,
    force_flush,
    *,
    is_kda,
    lower_bound,
) -> bool:
    """O(1) host-metadata check matching torch_adapter.cpp constraints."""
    if not hasattr(getattr(torch.ops, "npu", None), "fused_linear_replayssm_decode"):
        return False
    dev = mixed_qkv.device
    tensors = (
        a,
        b,
        A_log,
        dt_bias,
        initial_state,
        d_cache,
        k_cache,
        g_cache,
        out,
        ssm_state_indices,
        write_pos,
    )
    if any(t.device != dev for t in tensors) or (
        force_flush is not None and force_flush.device != dev
    ):
        return False
    if not (
        mixed_qkv.dtype == torch.bfloat16
        and a.dtype == torch.bfloat16
        and b.dtype == torch.bfloat16
        and out.dtype == torch.bfloat16
    ):
        return False
    if A_log.dtype != torch.float32 or g_cache.dtype != torch.float32:
        return False
    if dt_bias.dtype not in (torch.float32, torch.bfloat16):
        return False
    if initial_state.dtype not in (torch.float32, torch.bfloat16):
        return False
    if d_cache.dtype not in (torch.float32, torch.bfloat16):
        return False
    if k_cache.dtype != d_cache.dtype:
        return False
    if initial_state.dtype == torch.bfloat16 and d_cache.dtype == torch.float32:
        return False
    if ssm_state_indices.dtype != torch.int32 or write_pos.dtype != torch.int32:
        return False
    if force_flush is not None and force_flush.dtype != torch.int32:
        return False
    if lower_bound is not None and not is_kda:
        return False
    if (
        mixed_qkv.ndim != 2
        or initial_state.ndim != 4
        or d_cache.ndim != 4
        or k_cache.ndim != 4
        or out.ndim != 4
        or g_cache.ndim != (4 if is_kda else 3)
        or ssm_state_indices.ndim != 1
        or write_pos.ndim != 1
        or (force_flush is not None and force_flush.ndim != 1)
    ):
        return False
    if not (
        d_cache.is_contiguous()
        and k_cache.is_contiguous()
        and g_cache.is_contiguous()
        and out.is_contiguous()
    ):
        return False

    bs = mixed_qkv.shape[0]
    num_slots, hv, v, k = initial_state.shape
    h = k_cache.shape[1]
    max_cache_len = d_cache.shape[2]
    if not (
        h > 0
        and hv > 0
        and (hv % h) == 0
        and hv <= 256
        and k in (64, 128)
        and 1 <= v <= 128
        and 1 <= max_cache_len <= 32
        and mixed_qkv.shape[1] == 2 * h * k + hv * v
        and d_cache.shape == (num_slots, hv, max_cache_len, v)
        and k_cache.shape == (num_slots, h, max_cache_len, k)
        and g_cache.shape
        == ((num_slots, hv, max_cache_len, k) if is_kda else (num_slots, hv, max_cache_len))
        and out.shape == (bs, 1, hv, v)
        and ssm_state_indices.shape[0] == bs
        and write_pos.shape[0] == bs
        and (force_flush is None or force_flush.shape[0] == bs)
        and A_log.numel() == hv
        and b.shape == (bs, hv)
    ):
        return False
    if is_kda:
        if not (
            a.shape in ((bs, hv, k), (bs, hv * k))
            and dt_bias.shape in ((hv, k), (hv * k,))
        ):
            return False
    else:
        if not (a.shape == (bs, hv) and dt_bias.shape == (hv,)):
            return False
    s0, s1, s2, s3 = initial_state.stride()
    return s3 == 1 and s2 == k and s1 == v * k and s0 >= hv * v * k


@register_impl(_IMPL_NAME, "auto")
def _auto_impl(
    mixed_qkv,
    a,
    b,
    A_log,
    dt_bias,
    scale,
    initial_state,
    d_cache,
    k_cache,
    g_cache,
    out,
    ssm_state_indices,
    write_pos,
    force_flush=None,
    use_qk_l2norm_in_kernel=False,
    is_kda=False,
    lower_bound=None,
):
    if _can_use_ascendc(
        mixed_qkv,
        a,
        b,
        A_log,
        dt_bias,
        initial_state,
        d_cache,
        k_cache,
        g_cache,
        out,
        ssm_state_indices,
        write_pos,
        force_flush,
        is_kda=is_kda,
        lower_bound=lower_bound,
    ):
        return _ascendc_impl(
            mixed_qkv,
            a,
            b,
            A_log,
            dt_bias,
            scale,
            initial_state,
            d_cache,
            k_cache,
            g_cache,
            out,
            ssm_state_indices,
            write_pos,
            force_flush=force_flush,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            is_kda=is_kda,
            lower_bound=lower_bound,
        )
    return _triton_impl(
        mixed_qkv,
        a,
        b,
        A_log,
        dt_bias,
        scale,
        initial_state,
        d_cache,
        k_cache,
        g_cache,
        out,
        ssm_state_indices,
        write_pos,
        force_flush=force_flush,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        is_kda=is_kda,
        lower_bound=lower_bound,
    )


@register_impl(_IMPL_NAME, "ascendc")
def _ascendc_impl(
    mixed_qkv,
    a,
    b,
    A_log,
    dt_bias,
    scale,
    initial_state,
    d_cache,
    k_cache,
    g_cache,
    out,
    ssm_state_indices,
    write_pos,
    force_flush=None,
    use_qk_l2norm_in_kernel=False,
    is_kda=False,
    lower_bound=None,
):
    torch.ops.npu.fused_linear_replayssm_decode(
        mixed_qkv,
        a,
        b,
        A_log,
        dt_bias,
        float(scale),
        initial_state,
        d_cache,
        k_cache,
        g_cache,
        out,
        ssm_state_indices,
        write_pos,
        force_flush,
        bool(use_qk_l2norm_in_kernel),
        bool(is_kda),
        float(lower_bound) if lower_bound is not None else None,
    )
    return out, initial_state


@register_impl(_IMPL_NAME, "triton")
def _triton_impl(*args, **kwargs):
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.attention.fused_linear_replayssm_decode import (
            fused_linear_replayssm_decode_triton,
        )

        _triton_fn = fused_linear_replayssm_decode_triton
    return _triton_fn(*args, **kwargs)


@register_impl(_IMPL_NAME, "torch_native")
def _torch_native_impl(*args, **kwargs):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.attention.fused_linear_replayssm_decode import (
            fused_linear_replayssm_decode,
        )

        _torch_native_fn = fused_linear_replayssm_decode
    return _torch_native_fn(*args, **kwargs)


@register_operator(_IMPL_NAME)
def fused_linear_replayssm_decode(
    mixed_qkv,
    a,
    b,
    A_log,
    dt_bias,
    scale,
    initial_state,
    d_cache,
    k_cache,
    g_cache,
    out,
    ssm_state_indices,
    write_pos,
    force_flush=None,
    use_qk_l2norm_in_kernel=False,
    is_kda=False,
    lower_bound=None,
    *,
    impl="auto",
):
    """Buffered output-only linear-attention decode (ReplaySSM Part A) for GDN and KDA.

    ``auto`` selects ``ascendc`` on arch 2201 and arch 3510 when the input dtypes,
    shapes, strides, and cache length satisfy the Ascend C kernel constraints
    (falling back to ``triton`` otherwise). Reconstructs
    the recurrent readout from ``initial_state`` plus the per-slot ring buffers up
    to ``write_pos``, writes ``out`` in place, and either appends the current token
    to the ring or folds the ring plus current token back into ``initial_state`` on
    natural wrap (``write_pos >= L - 1``) or ``force_flush != 0``.

    Args:
        mixed_qkv: Tensor ``[B, 2*H*K + HV*V]`` (packed Q, K, V after conv1d).
        a: Gate input tensor, ``[B, HV]`` for GDN or ``[B, HV, K]`` / ``[B, HV*K]`` for KDA.
        b: Beta logit tensor ``[B, HV]``.
        A_log: Per-value-head log decay scale ``[HV]`` (float32).
        dt_bias: Gate bias tensor, ``[HV]`` for GDN or ``[HV, K]`` / ``[HV*K]`` for KDA.
        scale: Query scaling factor (float).
        initial_state: Checkpoint state pool ``[num_slots, HV, V, K]`` (updated in place on flush).
        d_cache: Ring buffer of corrected delta vectors ``[num_slots, HV, L, V]`` (updated in place).
        k_cache: Ring buffer of keys ``[num_slots, H, L, K]`` (updated in place).
        g_cache: Ring buffer of float32 log-decay gates, ``[num_slots, HV, L]`` for GDN
            or ``[num_slots, HV, L, K]`` for KDA (updated in place).
        out: Output buffer ``[B, 1, HV, V]`` (written in place).
        ssm_state_indices: Physical slot index per row ``[B]`` (int32; negative rows zero ``out``).
        write_pos: Ring write cursor per row ``[B]`` (int32).
        force_flush: Optional int32 mask ``[B]``; non-zero forces a flush into ``initial_state``.
        use_qk_l2norm_in_kernel: Whether to L2-normalize Q and K before scaling/recurrence.
        is_kda: ``False`` for scalar-gate GDN, ``True`` for per-K-channel KDA.
        lower_bound: Optional float lower bound for KDA safe-gate sigmoid decay (KDA only).
        impl: Keyword-only backend selector: ``"auto"``, ``"ascendc"``, ``"triton"``,
            or ``"torch_native"``.

    Returns:
        Tuple ``(out, initial_state)`` referencing the mutated output and state tensors.
    """
    return get_impl_by_name(_IMPL_NAME, impl)(
        mixed_qkv,
        a,
        b,
        A_log,
        dt_bias,
        scale,
        initial_state,
        d_cache,
        k_cache,
        g_cache,
        out,
        ssm_state_indices,
        write_pos,
        force_flush=force_flush,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        is_kda=is_kda,
        lower_bound=lower_bound,
    )
