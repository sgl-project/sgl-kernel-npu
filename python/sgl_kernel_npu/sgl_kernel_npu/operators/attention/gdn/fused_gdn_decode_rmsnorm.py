"""Public fused 3-in-1 GDN Decode (Conv1d + Gating + State Update + Gated RMSNorm) operator."""

from __future__ import annotations

import os
from typing import Optional

import torch

from ....implementation.tilelang.attention.gdn import can_run_fused_gdn_decode_rmsnorm
from ...utils.generation import Generation
from ...utils.registry import get_impl_by_name, register_impl, register_operator
from ...utils.tilelang_utils import tilelang_available, tilelang_npuir_available

__all__ = ["can_run_fused_gdn_decode_rmsnorm", "fused_gdn_decode_rmsnorm"]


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
        return _tilelang_impl(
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
    from ....implementation.tilelang.attention.gdn.fused_gdn_decode_rmsnorm import (
        fused_gdn_decode_rmsnorm as impl_fn,
    )

    return impl_fn(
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
def _auto_arch22_impl(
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
        and tilelang_npuir_available()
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
        return _tilelang_arch22_impl(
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


@register_impl(
    "attention.gdn.fused_gdn_decode_rmsnorm",
    "tilelang",
    supported_generations={Generation.ARCH22},
)
def _tilelang_arch22_impl(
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
    from ....implementation.tilelang.attention.gdn.fused_gdn_decode_rmsnorm_arch22 import (
        fused_gdn_decode_rmsnorm_arch22,
    )

    return fused_gdn_decode_rmsnorm_arch22(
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


@register_impl("attention.gdn.fused_gdn_decode_rmsnorm", "torch_native")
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
    from ....implementation.torch_native.attention.gdn.fused_gdn_decode_rmsnorm import (
        fused_gdn_decode_rmsnorm as impl_fn,
    )

    return impl_fn(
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
    ``auto`` selects TileLang on ``Generation.ARCH35`` / ``Generation.ARCH22`` and
    falls back to ``torch_native`` when disabled (via ``SGL_NPU_DISABLE_TILELANG=1``,
    ``SGL_NPU_DISABLE_FUSED_GDN_DECODE=1``, or
    ``SGL_NPU_DISABLE_FUSED_GDN_DECODE_TILELANG=1``) or unavailable.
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
