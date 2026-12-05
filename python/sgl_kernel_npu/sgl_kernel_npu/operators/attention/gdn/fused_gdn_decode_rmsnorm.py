"""Public fused 3-in-1 GDN Decode (Conv1d + Gating + State Update + Gated RMSNorm) operator."""

from __future__ import annotations

import os
from typing import Optional

import torch

from ...utils.generation import Generation
from ...utils.registry import get_impl_by_name, register_impl, register_operator
from ...utils.tilelang_utils import tilelang_available

_SUPPORTED_WEIGHT_DTYPES = (torch.bfloat16, torch.float32)
_SUPPORTED_ACTIVATIONS = ("silu", "swish", "sigmoid")

_tilelang_mod = None
_torch_native_fn = None


def _get_tilelang_mod():
    global _tilelang_mod
    if _tilelang_mod is None:
        from ....implementation.tilelang.attention.gdn import (
            fused_gdn_decode_rmsnorm as mod,
        )

        _tilelang_mod = mod
    return _tilelang_mod


def can_run_fused_gdn_decode_rmsnorm(
    projected_states_qkvz: torch.Tensor,
    projected_states_ba: torch.Tensor,
    conv_weights_t: torch.Tensor,
    conv_state: torch.Tensor,
    ssm_state: torch.Tensor,
    cache_indices: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_weight: Optional[torch.Tensor],
    num_k_heads: int,
    num_v_heads: int,
    activation: str = "silu",
    conv_bias: Optional[torch.Tensor] = None,
) -> bool:
    """Fast metadata-only check (zero device sync, zero TileLang import) for TileLang 3-in-1 GDN Decode."""
    apply_norm = norm_weight is not None
    if apply_norm and str(activation).lower() not in _SUPPORTED_ACTIVATIONS:
        return False
    if (
        projected_states_qkvz.device.type != "npu"
        or projected_states_qkvz.ndim != 2
        or projected_states_ba.ndim != 2
        or conv_weights_t.ndim != 2
        or conv_state.ndim != 3
        or ssm_state.ndim != 4
        or cache_indices.ndim != 1
        or A_log.ndim != 1
        or dt_bias.ndim != 1
        or (apply_norm and norm_weight.ndim != 1)
        or (conv_bias is not None and conv_bias.ndim != 1)
    ):
        return False

    dev = projected_states_qkvz.device
    if not (
        projected_states_ba.device == dev
        and conv_weights_t.device == dev
        and conv_state.device == dev
        and ssm_state.device == dev
        and cache_indices.device == dev
        and A_log.device == dev
        and dt_bias.device == dev
        and (not apply_norm or norm_weight.device == dev)
        and (conv_bias is None or conv_bias.device == dev)
    ):
        return False

    if not (
        projected_states_qkvz.dtype == torch.bfloat16
        and projected_states_ba.dtype == torch.bfloat16
        and conv_weights_t.dtype == torch.bfloat16
        and conv_state.dtype == torch.bfloat16
        and ssm_state.dtype in (torch.bfloat16, torch.float32)
        and cache_indices.dtype in (torch.int32, torch.int64)
        and A_log.dtype in _SUPPORTED_WEIGHT_DTYPES
        and dt_bias.dtype in _SUPPORTED_WEIGHT_DTYPES
        and (not apply_norm or norm_weight.dtype in _SUPPORTED_WEIGHT_DTYPES)
        and (conv_bias is None or conv_bias.dtype in _SUPPORTED_WEIGHT_DTYPES)
    ):
        return False

    if not (
        projected_states_qkvz.is_contiguous()
        and projected_states_ba.is_contiguous()
        and conv_weights_t.is_contiguous()
        and conv_state.is_contiguous()
        and ssm_state.is_contiguous()
        and cache_indices.is_contiguous()
        and A_log.is_contiguous()
        and dt_bias.is_contiguous()
        and (not apply_norm or norm_weight.is_contiguous())
        and (conv_bias is None or conv_bias.is_contiguous())
    ):
        return False

    nk = int(num_k_heads)
    nv = int(num_v_heads)
    if nk <= 0 or nv <= 0 or nv % nk != 0 or not (1 <= nv // nk <= 8):
        return False

    d = int(ssm_state.shape[2])
    if d != 128 or int(ssm_state.shape[3]) != d or int(ssm_state.shape[1]) != nv:
        return False

    bs = int(projected_states_qkvz.shape[0])
    qkv_dim = (2 * nk + nv) * d
    qkvz_dim = qkv_dim + nv * d
    in_cols = int(projected_states_qkvz.shape[1])
    valid_cols = (in_cols == qkvz_dim) if apply_norm else (in_cols in (qkv_dim, qkvz_dim))
    return (
        valid_cols
        and int(projected_states_ba.shape[0]) == bs
        and int(projected_states_ba.shape[1]) == 2 * nv
        and int(cache_indices.shape[0]) == bs
        and int(conv_weights_t.shape[0]) == 4
        and int(conv_weights_t.shape[1]) == qkv_dim
        and int(conv_state.shape[1]) >= 3
        and int(conv_state.shape[2]) == qkv_dim
        and int(conv_state.shape[0]) == int(ssm_state.shape[0])
        and int(A_log.shape[0]) == nv
        and int(dt_bias.shape[0]) == nv
        and (not apply_norm or int(norm_weight.shape[0]) == d)
        and (conv_bias is None or int(conv_bias.shape[0]) == qkv_dim)
    )


def _fallback_3kernel_impl(
    projected_states_qkvz,
    projected_states_ba,
    conv_weights_t,
    conv_state,
    ssm_state,
    cache_indices,
    A_log,
    dt_bias,
    norm_weight,
    num_k_heads,
    num_v_heads,
    scale,
    norm_eps,
    activation,
    conv_bias=None,
):
    if conv_bias is not None or conv_state.shape[1] != 3:
        return _torch_native_impl(
            projected_states_qkvz,
            projected_states_ba,
            conv_weights_t,
            conv_state,
            ssm_state,
            cache_indices,
            A_log,
            dt_bias,
            norm_weight,
            num_k_heads,
            num_v_heads,
            scale,
            norm_eps,
            activation,
            conv_bias,
        )
    try:
        from .fused_conv1d_decode_gating import fused_conv1d_decode_gating
        from .fused_rmsnorm_gated_strided_z import fused_rmsnorm_gated_strided_z
        from .recurrent_gated_delta_rule import recurrent_gated_delta_rule
    except ImportError:
        return _torch_native_impl(
            projected_states_qkvz,
            projected_states_ba,
            conv_weights_t,
            conv_state,
            ssm_state,
            cache_indices,
            A_log,
            dt_bias,
            norm_weight,
            num_k_heads,
            num_v_heads,
            scale,
            norm_eps,
            activation,
            conv_bias,
        )

    bs = int(projected_states_qkvz.shape[0])
    d = int(ssm_state.shape[2])
    nk = int(num_k_heads)
    nv = int(num_v_heads)
    qkv_dim = (2 * nk + nv) * d
    if bs == 0:
        return torch.empty(
            (0, nv * d),
            dtype=projected_states_qkvz.dtype,
            device=projected_states_qkvz.device,
        )

    mixed_out, g_out, beta_out = fused_conv1d_decode_gating(
        projected_states_qkvz,
        projected_states_ba,
        conv_weights_t,
        conv_state,
        cache_indices,
        A_log,
        dt_bias,
        nv,
    )
    ones = torch.ones((bs,), dtype=torch.int32, device=cache_indices.device)
    scale_val = float(d**-0.5) if scale is None else float(scale)
    core_attn_out = recurrent_gated_delta_rule(
        mixed_out.view(bs, 1, qkv_dim),
        ssm_state,
        beta=beta_out.view(bs, 1, nv),
        scale=scale_val,
        actual_seq_lengths=ones,
        ssm_state_indices=cache_indices.view(bs, 1),
        nk=nk,
        nv=nv,
        cache_indices=cache_indices,
        num_accepted_tokens=ones,
        g=g_out.view(bs, 1, nv),
    )
    if norm_weight is None:
        return core_attn_out.reshape(bs, nv * d).to(projected_states_qkvz.dtype)
    act = str(activation).lower()
    if act in ("silu", "swish"):
        return fused_rmsnorm_gated_strided_z(
            core_attn_out.view(bs, nv, d).contiguous(),
            projected_states_qkvz,
            norm_weight,
            qkv_dim,
            norm_eps,
        )
    if act == "sigmoid":
        x = core_attn_out.view(bs, nv, d).float()
        z = projected_states_qkvz[:, qkv_dim : qkv_dim + nv * d].view(bs, nv, d).float()
        rstd = torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + float(norm_eps))
        y = (x * rstd) * norm_weight.float()[None, None, :] * torch.sigmoid(z)
        return y.reshape(bs, nv * d).to(projected_states_qkvz.dtype)
    raise ValueError(f"Unsupported activation: {activation!r}")


@register_impl(
    "attention.gdn.fused_gdn_decode_rmsnorm",
    "auto",
    supported_generations={Generation.ARCH35},
)
def _auto_arch35_impl(
    projected_states_qkvz,
    projected_states_ba,
    conv_weights_t,
    conv_state,
    ssm_state,
    cache_indices,
    A_log,
    dt_bias,
    norm_weight,
    num_k_heads,
    num_v_heads,
    scale,
    norm_eps,
    activation,
    conv_bias,
):
    if (
        os.environ.get("SGL_NPU_DISABLE_FUSED_GDN_DECODE", "0") != "1"
        and os.environ.get("SGL_NPU_DISABLE_FUSED_GDN_DECODE_TILELANG", "0") != "1"
        and tilelang_available()
        and can_run_fused_gdn_decode_rmsnorm(
            projected_states_qkvz,
            projected_states_ba,
            conv_weights_t,
            conv_state,
            ssm_state,
            cache_indices,
            A_log,
            dt_bias,
            norm_weight,
            num_k_heads,
            num_v_heads,
            activation=activation,
            conv_bias=conv_bias,
        )
    ):
        return _get_tilelang_mod().fused_gdn_decode_rmsnorm(
            projected_states_qkvz,
            projected_states_ba,
            conv_weights_t,
            conv_state,
            ssm_state,
            cache_indices,
            A_log,
            dt_bias,
            norm_weight,
            num_k_heads,
            num_v_heads,
            scale=scale,
            norm_eps=norm_eps,
            activation=activation,
            conv_bias=conv_bias,
        )
    return _fallback_3kernel_impl(
        projected_states_qkvz,
        projected_states_ba,
        conv_weights_t,
        conv_state,
        ssm_state,
        cache_indices,
        A_log,
        dt_bias,
        norm_weight,
        num_k_heads,
        num_v_heads,
        scale,
        norm_eps,
        activation,
        conv_bias,
    )


@register_impl(
    "attention.gdn.fused_gdn_decode_rmsnorm",
    "tilelang",
    supported_generations={Generation.ARCH35},
)
def _tilelang_impl(
    projected_states_qkvz,
    projected_states_ba,
    conv_weights_t,
    conv_state,
    ssm_state,
    cache_indices,
    A_log,
    dt_bias,
    norm_weight,
    num_k_heads,
    num_v_heads,
    scale,
    norm_eps,
    activation,
    conv_bias,
):
    return _get_tilelang_mod().fused_gdn_decode_rmsnorm(
        projected_states_qkvz,
        projected_states_ba,
        conv_weights_t,
        conv_state,
        ssm_state,
        cache_indices,
        A_log,
        dt_bias,
        norm_weight,
        num_k_heads,
        num_v_heads,
        scale=scale,
        norm_eps=norm_eps,
        activation=activation,
        conv_bias=conv_bias,
    )


@register_impl(
    "attention.gdn.fused_gdn_decode_rmsnorm",
    "auto",
    supported_generations={Generation.ARCH22},
)
@register_impl(
    "attention.gdn.fused_gdn_decode_rmsnorm",
    "triton",
    supported_generations={Generation.ARCH22, Generation.ARCH35},
)
def _triton_fallback_impl(
    projected_states_qkvz,
    projected_states_ba,
    conv_weights_t,
    conv_state,
    ssm_state,
    cache_indices,
    A_log,
    dt_bias,
    norm_weight,
    num_k_heads,
    num_v_heads,
    scale,
    norm_eps,
    activation,
    conv_bias,
):
    return _fallback_3kernel_impl(
        projected_states_qkvz,
        projected_states_ba,
        conv_weights_t,
        conv_state,
        ssm_state,
        cache_indices,
        A_log,
        dt_bias,
        norm_weight,
        num_k_heads,
        num_v_heads,
        scale,
        norm_eps,
        activation,
        conv_bias,
    )


@register_impl(
    "attention.gdn.fused_gdn_decode_rmsnorm",
    "torch_native",
    supported_generations={Generation.ARCH22, Generation.ARCH35},
)
def _torch_native_impl(
    projected_states_qkvz,
    projected_states_ba,
    conv_weights_t,
    conv_state,
    ssm_state,
    cache_indices,
    A_log,
    dt_bias,
    norm_weight,
    num_k_heads,
    num_v_heads,
    scale,
    norm_eps,
    activation,
    conv_bias,
):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ....implementation.torch_native.attention.gdn.fused_gdn_decode_rmsnorm import (
            fused_gdn_decode_rmsnorm,
        )

        _torch_native_fn = fused_gdn_decode_rmsnorm
    return _torch_native_fn(
        projected_states_qkvz,
        projected_states_ba,
        conv_weights_t,
        conv_state,
        ssm_state,
        cache_indices,
        A_log,
        dt_bias,
        norm_weight,
        num_k_heads,
        num_v_heads,
        scale=scale,
        norm_eps=norm_eps,
        activation=activation,
        conv_bias=conv_bias,
    )


@register_operator("attention.gdn.fused_gdn_decode_rmsnorm")
def fused_gdn_decode_rmsnorm(
    projected_states_qkvz: torch.Tensor,
    projected_states_ba: torch.Tensor,
    conv_weights_t: torch.Tensor,
    conv_state: torch.Tensor,
    ssm_state: torch.Tensor,
    cache_indices: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_weight: Optional[torch.Tensor],
    num_k_heads: int,
    num_v_heads: int,
    scale: Optional[float] = None,
    norm_eps: float = 1e-6,
    activation: str = "silu",
    conv_bias: Optional[torch.Tensor] = None,
    *,
    impl: str = "auto",
) -> torch.Tensor:
    """Fused 3-in-1 GDN Decode (Conv1d + Gating + State Update + optional Gated RMSNorm).

    Updates ``conv_state`` and ``ssm_state`` in place for valid ``cache_indices >= 0``
    and returns contiguous BF16 ``[B, NV * 128]`` (zeroed for padded slots ``< 0``).
    When ``norm_weight`` is ``None``, skips gated RMSNorm and outputs raw GDN values
    (accepting either ``[B, QKV_DIM]`` or ``[B, QKVZ_DIM]``). Supports both BF16 and
    FP32 ``ssm_state``, optional ``conv_bias``, and ``conv_state`` with ``win_len >= 3``.
    ``auto`` selects TileLang on ``Generation.ARCH35`` when available.
    """
    return get_impl_by_name("attention.gdn.fused_gdn_decode_rmsnorm", impl)(
        projected_states_qkvz,
        projected_states_ba,
        conv_weights_t,
        conv_state,
        ssm_state,
        cache_indices,
        A_log,
        dt_bias,
        norm_weight,
        num_k_heads,
        num_v_heads,
        scale,
        norm_eps,
        activation,
        conv_bias,
    )
