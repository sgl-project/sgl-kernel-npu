"""Public Ascend 950 (arch35) & 910B (arch22) single-launch all-layer GDN SSM commit operator."""

from __future__ import annotations

import os

from ....implementation.tilelang.attention.gdn import can_run_fused_gdn_commit
from ...utils.generation import Generation
from ...utils.registry import get_impl_by_name, register_impl, register_operator
from ...utils.tilelang_utils import tilelang_available, tilelang_npuir_available

__all__ = ["can_run_fused_gdn_commit", "fused_gdn_commit"]


@register_impl(
    "attention.gdn.fused_gdn_commit", "auto", supported_generations={Generation.ARCH35}
)
def _auto_arch35_impl(
    ssm_states_all,
    rec_k_all,
    rec_v_all,
    rec_g_all,
    dst_slots,
    last_steps,
    track_slots,
    track_steps,
):
    if (
        os.environ.get("SGL_NPU_DISABLE_FUSED_GDN_COMMIT_TILELANG", "0") != "1"
        and os.environ.get("SGL_NPU_DISABLE_FUSED_GDN_VERIFY_TILELANG", "0") != "1"
        and tilelang_available()
        and can_run_fused_gdn_commit(
            ssm_states_all,
            rec_k_all,
            rec_v_all,
            rec_g_all,
            dst_slots,
            last_steps,
            track_slots=track_slots,
            track_steps=track_steps,
        )
    ):
        return _tilelang_impl(
            ssm_states_all,
            rec_k_all,
            rec_v_all,
            rec_g_all,
            dst_slots,
            last_steps,
            track_slots,
            track_steps,
        )
    return _torch_native_impl(
        ssm_states_all,
        rec_k_all,
        rec_v_all,
        rec_g_all,
        dst_slots,
        last_steps,
        track_slots,
        track_steps,
    )


@register_impl(
    "attention.gdn.fused_gdn_commit",
    "tilelang",
    supported_generations={Generation.ARCH35},
)
def _tilelang_impl(
    ssm_states_all,
    rec_k_all,
    rec_v_all,
    rec_g_all,
    dst_slots,
    last_steps,
    track_slots,
    track_steps,
):
    from ....implementation.tilelang.attention.gdn.fused_gdn_commit import (
        fused_gdn_commit as impl_fn,
    )

    return impl_fn(
        ssm_states_all,
        rec_k_all,
        rec_v_all,
        rec_g_all,
        dst_slots,
        last_steps,
        track_slots=track_slots,
        track_steps=track_steps,
    )


@register_impl(
    "attention.gdn.fused_gdn_commit", "auto", supported_generations={Generation.ARCH22}
)
def _auto_arch22_impl(
    ssm_states_all,
    rec_k_all,
    rec_v_all,
    rec_g_all,
    dst_slots,
    last_steps,
    track_slots,
    track_steps,
):
    if (
        os.environ.get("SGL_NPU_DISABLE_FUSED_GDN_COMMIT_TILELANG", "0") != "1"
        and os.environ.get("SGL_NPU_DISABLE_FUSED_GDN_VERIFY_TILELANG", "0") != "1"
        and tilelang_npuir_available()
        and can_run_fused_gdn_commit(
            ssm_states_all,
            rec_k_all,
            rec_v_all,
            rec_g_all,
            dst_slots,
            last_steps,
            track_slots=track_slots,
            track_steps=track_steps,
        )
    ):
        return _tilelang_arch22_impl(
            ssm_states_all,
            rec_k_all,
            rec_v_all,
            rec_g_all,
            dst_slots,
            last_steps,
            track_slots,
            track_steps,
        )
    return _torch_native_impl(
        ssm_states_all,
        rec_k_all,
        rec_v_all,
        rec_g_all,
        dst_slots,
        last_steps,
        track_slots,
        track_steps,
    )


@register_impl(
    "attention.gdn.fused_gdn_commit",
    "tilelang",
    supported_generations={Generation.ARCH22},
)
def _tilelang_arch22_impl(
    ssm_states_all,
    rec_k_all,
    rec_v_all,
    rec_g_all,
    dst_slots,
    last_steps,
    track_slots,
    track_steps,
):
    from ....implementation.tilelang.attention.gdn.fused_gdn_commit_arch22 import (
        fused_gdn_commit_arch22,
    )

    return fused_gdn_commit_arch22(
        ssm_states_all,
        rec_k_all,
        rec_v_all,
        rec_g_all,
        dst_slots,
        last_steps,
        track_slots=track_slots,
        track_steps=track_steps,
    )


@register_impl("attention.gdn.fused_gdn_commit", "torch_native")
def _torch_native_impl(
    ssm_states_all,
    rec_k_all,
    rec_v_all,
    rec_g_all,
    dst_slots,
    last_steps,
    track_slots,
    track_steps,
):
    from ....implementation.torch_native.attention.gdn.fused_gdn_commit import (
        fused_gdn_commit as impl_fn,
    )

    return impl_fn(
        ssm_states_all,
        rec_k_all,
        rec_v_all,
        rec_g_all,
        dst_slots,
        last_steps,
        track_slots=track_slots,
        track_steps=track_steps,
    )


@register_operator("attention.gdn.fused_gdn_commit")
def fused_gdn_commit(
    ssm_states_all,
    rec_k_all,
    rec_v_all,
    rec_g_all,
    dst_slots,
    last_steps,
    *,
    track_slots=None,
    track_steps=None,
    impl="auto",
):
    """Commit accepted speculative GDN states in place across all layers in a single launch.

    ``auto`` selects TileLang on ``Generation.ARCH35`` (56-AIV double-buffered streaming
    for ``1 <= k_ver <= 8`` and 28-AIC + 56-AIV triad Cube outer-product accumulation for
    ``9 <= k_ver <= 16``) and NPUIR TileLang on ``Generation.ARCH22``, falling back
    transparently to ``torch_native`` when disabled (via ``SGL_NPU_DISABLE_TILELANG=1``,
    ``SGL_NPU_DISABLE_FUSED_GDN_COMMIT_TILELANG=1``, or
    ``SGL_NPU_DISABLE_FUSED_GDN_VERIFY_TILELANG=1``) or unavailable.

    Out-of-range destination slots (``dst_slots[b] < 0`` or ``>= num_slots``) or steps
    (``last_steps[b] < 0`` or ``>= k_ver``) skip request ``b`` (including any tracking
    checkpoint) without touching other slots. Out-of-range tracking slots
    (``track_slots[b] < 0`` or ``>= num_slots``) or steps skip only the tracking write
    while still committing valid ``dst_slots[b]``.
    """
    return get_impl_by_name("attention.gdn.fused_gdn_commit", impl)(
        ssm_states_all,
        rec_k_all,
        rec_v_all,
        rec_g_all,
        dst_slots,
        last_steps,
        track_slots,
        track_steps,
    )
