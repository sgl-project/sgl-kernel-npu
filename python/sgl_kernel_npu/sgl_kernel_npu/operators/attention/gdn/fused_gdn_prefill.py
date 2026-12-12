"""Public Ascend 950 (arch35) & 910B (arch22) pure-TileLang fused GDN prefill operator."""

from __future__ import annotations

import os

from ....implementation.tilelang.attention.gdn import (
    build_gdn_prefill_chunk_meta,
    can_run_fused_gdn_prefill,
)
from ...utils.generation import Generation
from ...utils.registry import get_impl_by_name, register_impl, register_operator
from ...utils.tilelang_utils import tilelang_available, tilelang_npuir_available

__all__ = [
    "build_gdn_prefill_chunk_meta",
    "can_run_fused_gdn_prefill",
    "fused_gdn_prefill",
]


@register_impl(
    "attention.gdn.fused_gdn_prefill",
    "tilelang",
    supported_generations={Generation.ARCH35},
)
def _tilelang_impl(
    mixed_qkv,
    a,
    b,
    A_log,
    dt_bias,
    ssm_states,
    cache_indices,
    cu_seqlens,
    chunk_indices,
    chunk_offsets,
    num_k_heads,
    num_v_heads,
    total_valid_tokens,
    ckpt_chunk_idx,
    ckpt_dst_slots,
    norm_weight,
    norm_eps,
    activation,
    z_source,
    z_offset,
):
    from ....implementation.tilelang.attention.gdn.fused_gdn_prefill import (
        fused_gdn_prefill as impl_fn,
    )

    return impl_fn(
        mixed_qkv,
        a,
        b,
        A_log,
        dt_bias,
        ssm_states,
        cache_indices,
        cu_seqlens,
        chunk_indices,
        chunk_offsets,
        num_k_heads,
        num_v_heads,
        total_valid_tokens=total_valid_tokens,
        ckpt_chunk_idx=ckpt_chunk_idx,
        ckpt_dst_slots=ckpt_dst_slots,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        activation=activation,
        z_source=z_source,
        z_offset=z_offset,
    )


@register_impl(
    "attention.gdn.fused_gdn_prefill", "auto", supported_generations={Generation.ARCH35}
)
def _auto_arch35_impl(
    mixed_qkv,
    a,
    b,
    A_log,
    dt_bias,
    ssm_states,
    cache_indices,
    cu_seqlens,
    chunk_indices,
    chunk_offsets,
    num_k_heads,
    num_v_heads,
    total_valid_tokens,
    ckpt_chunk_idx,
    ckpt_dst_slots,
    norm_weight,
    norm_eps,
    activation,
    z_source,
    z_offset,
):
    if (
        os.environ.get("SGL_NPU_DISABLE_TILELANG", "0") != "1"
        and os.environ.get("SGL_NPU_DISABLE_FUSED_GDN_PREFILL_TILELANG", "0") != "1"
        and tilelang_available()
        and can_run_fused_gdn_prefill(
            mixed_qkv,
            a,
            b,
            A_log,
            dt_bias,
            ssm_states,
            cache_indices,
            cu_seqlens,
            num_k_heads,
            num_v_heads,
            norm_weight=norm_weight,
            activation=activation,
            z_source=z_source,
            z_offset=z_offset,
            ckpt_chunk_idx=ckpt_chunk_idx,
            ckpt_dst_slots=ckpt_dst_slots,
        )
    ):
        return _tilelang_impl(
            mixed_qkv,
            a,
            b,
            A_log,
            dt_bias,
            ssm_states,
            cache_indices,
            cu_seqlens,
            chunk_indices,
            chunk_offsets,
            num_k_heads,
            num_v_heads,
            total_valid_tokens,
            ckpt_chunk_idx,
            ckpt_dst_slots,
            norm_weight,
            norm_eps,
            activation,
            z_source,
            z_offset,
        )
    return _torch_native_impl(
        mixed_qkv,
        a,
        b,
        A_log,
        dt_bias,
        ssm_states,
        cache_indices,
        cu_seqlens,
        chunk_indices,
        chunk_offsets,
        num_k_heads,
        num_v_heads,
        total_valid_tokens,
        ckpt_chunk_idx,
        ckpt_dst_slots,
        norm_weight,
        norm_eps,
        activation,
        z_source,
        z_offset,
    )


@register_impl(
    "attention.gdn.fused_gdn_prefill", "auto", supported_generations={Generation.ARCH22}
)
def _auto_arch22_impl(
    mixed_qkv,
    a,
    b,
    A_log,
    dt_bias,
    ssm_states,
    cache_indices,
    cu_seqlens,
    chunk_indices,
    chunk_offsets,
    num_k_heads,
    num_v_heads,
    total_valid_tokens,
    ckpt_chunk_idx,
    ckpt_dst_slots,
    norm_weight,
    norm_eps,
    activation,
    z_source,
    z_offset,
):
    if (
        os.environ.get("SGL_NPU_DISABLE_TILELANG", "0") != "1"
        and os.environ.get("SGL_NPU_DISABLE_FUSED_GDN_PREFILL_TILELANG", "0") != "1"
        and tilelang_npuir_available()
        and can_run_fused_gdn_prefill(
            mixed_qkv,
            a,
            b,
            A_log,
            dt_bias,
            ssm_states,
            cache_indices,
            cu_seqlens,
            num_k_heads,
            num_v_heads,
            norm_weight=norm_weight,
            activation=activation,
            z_source=z_source,
            z_offset=z_offset,
            ckpt_chunk_idx=ckpt_chunk_idx,
            ckpt_dst_slots=ckpt_dst_slots,
        )
    ):
        return _tilelang_arch22_impl(
            mixed_qkv,
            a,
            b,
            A_log,
            dt_bias,
            ssm_states,
            cache_indices,
            cu_seqlens,
            chunk_indices,
            chunk_offsets,
            num_k_heads,
            num_v_heads,
            total_valid_tokens,
            ckpt_chunk_idx,
            ckpt_dst_slots,
            norm_weight,
            norm_eps,
            activation,
            z_source,
            z_offset,
        )
    return _torch_native_impl(
        mixed_qkv,
        a,
        b,
        A_log,
        dt_bias,
        ssm_states,
        cache_indices,
        cu_seqlens,
        chunk_indices,
        chunk_offsets,
        num_k_heads,
        num_v_heads,
        total_valid_tokens,
        ckpt_chunk_idx,
        ckpt_dst_slots,
        norm_weight,
        norm_eps,
        activation,
        z_source,
        z_offset,
    )


@register_impl(
    "attention.gdn.fused_gdn_prefill",
    "tilelang",
    supported_generations={Generation.ARCH22},
)
def _tilelang_arch22_impl(
    mixed_qkv,
    a,
    b,
    A_log,
    dt_bias,
    ssm_states,
    cache_indices,
    cu_seqlens,
    chunk_indices,
    chunk_offsets,
    num_k_heads,
    num_v_heads,
    total_valid_tokens,
    ckpt_chunk_idx,
    ckpt_dst_slots,
    norm_weight,
    norm_eps,
    activation,
    z_source,
    z_offset,
):
    from ....implementation.tilelang.attention.gdn.fused_gdn_prefill_arch22 import (
        fused_gdn_prefill_arch22,
    )

    return fused_gdn_prefill_arch22(
        mixed_qkv,
        a,
        b,
        A_log,
        dt_bias,
        ssm_states,
        cache_indices,
        cu_seqlens,
        chunk_indices,
        chunk_offsets,
        num_k_heads,
        num_v_heads,
        total_valid_tokens=total_valid_tokens,
        ckpt_chunk_idx=ckpt_chunk_idx,
        ckpt_dst_slots=ckpt_dst_slots,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        activation=activation,
        z_source=z_source,
        z_offset=z_offset,
    )


@register_impl("attention.gdn.fused_gdn_prefill", "torch_native")
def _torch_native_impl(
    mixed_qkv,
    a,
    b,
    A_log,
    dt_bias,
    ssm_states,
    cache_indices,
    cu_seqlens,
    chunk_indices,
    chunk_offsets,
    num_k_heads,
    num_v_heads,
    total_valid_tokens,
    ckpt_chunk_idx,
    ckpt_dst_slots,
    norm_weight,
    norm_eps,
    activation,
    z_source,
    z_offset,
):
    from ....implementation.torch_native.attention.gdn.fused_gdn_prefill import (
        fused_gdn_prefill as impl_fn,
    )

    return impl_fn(
        mixed_qkv,
        a,
        b,
        A_log,
        dt_bias,
        ssm_states,
        cache_indices,
        cu_seqlens,
        chunk_indices,
        chunk_offsets,
        num_k_heads,
        num_v_heads,
        total_valid_tokens=total_valid_tokens,
        ckpt_chunk_idx=ckpt_chunk_idx,
        ckpt_dst_slots=ckpt_dst_slots,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        activation=activation,
        z_source=z_source,
        z_offset=z_offset,
    )


@register_operator("attention.gdn.fused_gdn_prefill")
def fused_gdn_prefill(
    mixed_qkv,
    a,
    b,
    A_log,
    dt_bias,
    ssm_states,
    cache_indices,
    cu_seqlens,
    chunk_indices,
    chunk_offsets,
    num_k_heads,
    num_v_heads,
    total_valid_tokens=None,
    ckpt_chunk_idx=None,
    ckpt_dst_slots=None,
    norm_weight=None,
    norm_eps=1e-6,
    activation="silu",
    z_source=None,
    z_offset=0,
    *,
    impl="auto",
):
    """Run Ascend 950 (arch35) & 910B (arch22) fused GDN prefill with in-place state, checkpointing & optional Gated RMSNorm.

    ``auto`` selects TileLang-Ascend on ``Generation.ARCH35`` and NPUIR TileLang on
    ``Generation.ARCH22``, falling back transparently to ``torch_native`` when disabled
    or unavailable.
    """
    return get_impl_by_name("attention.gdn.fused_gdn_prefill", impl)(
        mixed_qkv,
        a,
        b,
        A_log,
        dt_bias,
        ssm_states,
        cache_indices,
        cu_seqlens,
        chunk_indices,
        chunk_offsets,
        num_k_heads,
        num_v_heads,
        total_valid_tokens,
        ckpt_chunk_idx,
        ckpt_dst_slots,
        norm_weight,
        norm_eps,
        activation,
        z_source,
        z_offset,
    )
