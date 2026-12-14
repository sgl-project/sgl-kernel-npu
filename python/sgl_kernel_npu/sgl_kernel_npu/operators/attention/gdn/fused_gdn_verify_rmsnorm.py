"""Public fused 3-in-1 GDN Speculative Verify + Gated RMSNorm operator."""

from __future__ import annotations

import os
from typing import Optional

import torch

from ....implementation.tilelang.attention.gdn import (
    FusedGDNVerifyWorkspace,
    can_run_fused_gdn_verify_rmsnorm,
    create_gdn_verify_workspace,
)
from ...utils.generation import Generation
from ...utils.registry import get_impl_by_name, register_impl, register_operator
from ...utils.tilelang_utils import tilelang_available, tilelang_npuir_available

__all__ = [
    "FusedGDNVerifyWorkspace",
    "can_run_fused_gdn_verify_rmsnorm",
    "create_gdn_verify_workspace",
    "fused_gdn_verify_rmsnorm",
]


@register_impl(
    "attention.gdn.fused_gdn_verify_rmsnorm",
    "auto",
    supported_generations={Generation.ARCH35},
)
def _auto_arch35_impl(
    qkvz,
    ba,
    conv_weights_t,
    conv_states,
    A_log,
    dt_bias,
    ssm_states,
    cache_indices,
    norm_weight,
    batch_size,
    k_ver,
    num_k_heads,
    num_v_heads,
    head_dim,
    scale,
    eps,
    norm_eps,
    activation,
    query_start_loc,
    workspace,
    linear_layer_idx,
    conv_bias,
):
    if (
        os.environ.get("SGL_NPU_DISABLE_FUSED_GDN_VERIFY_TILELANG", "0") != "1"
        and tilelang_available()
        and can_run_fused_gdn_verify_rmsnorm(
            qkvz,
            ba,
            conv_weights_t,
            conv_states,
            A_log,
            dt_bias,
            ssm_states,
            cache_indices,
            norm_weight,
            batch_size=batch_size,
            k_ver=k_ver,
            num_k_heads=num_k_heads,
            num_v_heads=num_v_heads,
            head_dim=head_dim,
            query_start_loc=query_start_loc,
            activation=activation,
            conv_bias=conv_bias,
        )
    ):
        return _tilelang_impl(
            qkvz,
            ba,
            conv_weights_t,
            conv_states,
            A_log,
            dt_bias,
            ssm_states,
            cache_indices,
            norm_weight,
            batch_size,
            k_ver,
            num_k_heads,
            num_v_heads,
            head_dim,
            scale,
            eps,
            norm_eps,
            activation,
            query_start_loc,
            workspace,
            linear_layer_idx,
            conv_bias,
        )
    return _torch_native_impl(
        qkvz,
        ba,
        conv_weights_t,
        conv_states,
        A_log,
        dt_bias,
        ssm_states,
        cache_indices,
        norm_weight,
        batch_size,
        k_ver,
        num_k_heads,
        num_v_heads,
        head_dim,
        scale,
        eps,
        norm_eps,
        activation,
        query_start_loc,
        workspace,
        linear_layer_idx,
        conv_bias,
    )


@register_impl(
    "attention.gdn.fused_gdn_verify_rmsnorm",
    "tilelang",
    supported_generations={Generation.ARCH35},
)
def _tilelang_impl(
    qkvz,
    ba,
    conv_weights_t,
    conv_states,
    A_log,
    dt_bias,
    ssm_states,
    cache_indices,
    norm_weight,
    batch_size,
    k_ver,
    num_k_heads,
    num_v_heads,
    head_dim,
    scale,
    eps,
    norm_eps,
    activation,
    query_start_loc,
    workspace,
    linear_layer_idx,
    conv_bias,
):
    from ....implementation.tilelang.attention.gdn.fused_gdn_verify_rmsnorm import (
        fused_gdn_verify_rmsnorm as impl_fn,
    )

    return impl_fn(
        qkvz,
        ba,
        conv_weights_t,
        conv_states,
        A_log,
        dt_bias,
        ssm_states,
        cache_indices,
        norm_weight,
        batch_size=batch_size,
        k_ver=k_ver,
        num_k_heads=num_k_heads,
        num_v_heads=num_v_heads,
        head_dim=head_dim,
        scale=scale,
        eps=eps,
        norm_eps=norm_eps,
        activation=activation,
        query_start_loc=query_start_loc,
        workspace=workspace,
        linear_layer_idx=linear_layer_idx,
        conv_bias=conv_bias,
    )


@register_impl(
    "attention.gdn.fused_gdn_verify_rmsnorm",
    "auto",
    supported_generations={Generation.ARCH22},
)
def _auto_arch22_impl(
    qkvz,
    ba,
    conv_weights_t,
    conv_states,
    A_log,
    dt_bias,
    ssm_states,
    cache_indices,
    norm_weight,
    batch_size,
    k_ver,
    num_k_heads,
    num_v_heads,
    head_dim,
    scale,
    eps,
    norm_eps,
    activation,
    query_start_loc,
    workspace,
    linear_layer_idx,
    conv_bias,
):
    if (
        os.environ.get("SGL_NPU_DISABLE_FUSED_GDN_VERIFY_TILELANG", "0") != "1"
        and tilelang_npuir_available()
        and can_run_fused_gdn_verify_rmsnorm(
            qkvz,
            ba,
            conv_weights_t,
            conv_states,
            A_log,
            dt_bias,
            ssm_states,
            cache_indices,
            norm_weight,
            batch_size=batch_size,
            k_ver=k_ver,
            num_k_heads=num_k_heads,
            num_v_heads=num_v_heads,
            head_dim=head_dim,
            query_start_loc=query_start_loc,
            activation=activation,
            conv_bias=conv_bias,
        )
    ):
        return _tilelang_arch22_impl(
            qkvz,
            ba,
            conv_weights_t,
            conv_states,
            A_log,
            dt_bias,
            ssm_states,
            cache_indices,
            norm_weight,
            batch_size,
            k_ver,
            num_k_heads,
            num_v_heads,
            head_dim,
            scale,
            eps,
            norm_eps,
            activation,
            query_start_loc,
            workspace,
            linear_layer_idx,
            conv_bias,
        )
    return _torch_native_impl(
        qkvz,
        ba,
        conv_weights_t,
        conv_states,
        A_log,
        dt_bias,
        ssm_states,
        cache_indices,
        norm_weight,
        batch_size,
        k_ver,
        num_k_heads,
        num_v_heads,
        head_dim,
        scale,
        eps,
        norm_eps,
        activation,
        query_start_loc,
        workspace,
        linear_layer_idx,
        conv_bias,
    )


@register_impl(
    "attention.gdn.fused_gdn_verify_rmsnorm",
    "tilelang",
    supported_generations={Generation.ARCH22},
)
def _tilelang_arch22_impl(
    qkvz,
    ba,
    conv_weights_t,
    conv_states,
    A_log,
    dt_bias,
    ssm_states,
    cache_indices,
    norm_weight,
    batch_size,
    k_ver,
    num_k_heads,
    num_v_heads,
    head_dim,
    scale,
    eps,
    norm_eps,
    activation,
    query_start_loc,
    workspace,
    linear_layer_idx,
    conv_bias,
):
    from ....implementation.tilelang.attention.gdn.fused_gdn_verify_rmsnorm_arch22 import (
        fused_gdn_verify_rmsnorm_arch22,
    )

    return fused_gdn_verify_rmsnorm_arch22(
        qkvz,
        ba,
        conv_weights_t,
        conv_states,
        A_log,
        dt_bias,
        ssm_states,
        cache_indices,
        norm_weight,
        batch_size=batch_size,
        k_ver=k_ver,
        num_k_heads=num_k_heads,
        num_v_heads=num_v_heads,
        head_dim=head_dim,
        scale=scale,
        eps=eps,
        norm_eps=norm_eps,
        activation=activation,
        query_start_loc=query_start_loc,
        workspace=workspace,
        linear_layer_idx=linear_layer_idx,
        conv_bias=conv_bias,
    )


@register_impl("attention.gdn.fused_gdn_verify_rmsnorm", "torch_native")
def _torch_native_impl(
    qkvz,
    ba,
    conv_weights_t,
    conv_states,
    A_log,
    dt_bias,
    ssm_states,
    cache_indices,
    norm_weight,
    batch_size,
    k_ver,
    num_k_heads,
    num_v_heads,
    head_dim,
    scale,
    eps,
    norm_eps,
    activation,
    query_start_loc,
    workspace,
    linear_layer_idx,
    conv_bias,
):
    from ....implementation.torch_native.attention.gdn.fused_gdn_verify_rmsnorm import (
        fused_gdn_verify_rmsnorm as impl_fn,
    )

    return impl_fn(
        qkvz,
        ba,
        conv_weights_t,
        conv_states,
        A_log,
        dt_bias,
        ssm_states,
        cache_indices,
        norm_weight,
        batch_size=batch_size,
        k_ver=k_ver,
        num_k_heads=num_k_heads,
        num_v_heads=num_v_heads,
        head_dim=head_dim,
        scale=scale,
        eps=eps,
        norm_eps=norm_eps,
        activation=activation,
        query_start_loc=query_start_loc,
        workspace=workspace,
        linear_layer_idx=linear_layer_idx,
        conv_bias=conv_bias,
    )


@register_operator("attention.gdn.fused_gdn_verify_rmsnorm")
def fused_gdn_verify_rmsnorm(
    qkvz: torch.Tensor,
    ba: torch.Tensor,
    conv_weights_t: torch.Tensor,
    conv_states: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    norm_weight: Optional[torch.Tensor],
    *,
    batch_size: int,
    k_ver: int,
    num_k_heads: int,
    num_v_heads: int,
    head_dim: int = 128,
    scale: Optional[float] = None,
    eps: float = 1e-6,
    norm_eps: float = 1e-6,
    activation: str = "silu",
    query_start_loc: Optional[torch.Tensor] = None,
    workspace=None,
    linear_layer_idx: int = 0,
    conv_bias: Optional[torch.Tensor] = None,
    impl: str = "auto",
):
    """Fused 3-in-1 GDN Speculative Verify (Conv1d + WY + Cube Verify + optional Gated RMSNorm).

    Updates ``conv_states`` in place, writes compact verify records ``(rec_k, rec_v, rec_g)``
    into ``workspace`` (or fresh tensors when ``workspace is None``), and returns
    ``(out, rec_k, rec_v, rec_g)`` where ``out`` is contiguous BF16 ``[B * K_VER, NV * 128]``.
    ``auto`` selects TileLang on ``Generation.ARCH35`` (TileLang-Ascend) and
    ``Generation.ARCH22`` (TileLang-NPUIR) across ``k_ver in [1, 16]`` for BF16
    SSM states (and ``k_ver in [1, 8]`` for FP32 SSM states), ``G in [1, 8]``, optional
    ``conv_bias``, and optional ``norm_weight=None``, falling back transparently to
    ``torch_native``.
    """
    return get_impl_by_name("attention.gdn.fused_gdn_verify_rmsnorm", impl)(
        qkvz,
        ba,
        conv_weights_t,
        conv_states,
        A_log,
        dt_bias,
        ssm_states,
        cache_indices,
        norm_weight,
        batch_size,
        k_ver,
        num_k_heads,
        num_v_heads,
        head_dim,
        scale,
        eps,
        norm_eps,
        activation,
        query_start_loc,
        workspace,
        linear_layer_idx,
        conv_bias,
    )
