"""Public Ascend 950 (arch35) single-launch all-layer GDN SSM commit operator."""

from __future__ import annotations

import os
from typing import Optional

import torch

from ...utils.generation import Generation
from ...utils.registry import get_impl_by_name, register_impl, register_operator
from ...utils.tilelang_utils import tilelang_available, tilelang_npuir_available

_tilelang_mod = None
_torch_native_fn = None


def _get_tilelang_mod():
    global _tilelang_mod
    if _tilelang_mod is None:
        from ....implementation.tilelang.attention.gdn import fused_gdn_commit as mod

        _tilelang_mod = mod
    return _tilelang_mod


def can_run_fused_gdn_commit(
    ssm_states_all: torch.Tensor,
    rec_k_all: torch.Tensor,
    rec_v_all: torch.Tensor,
    rec_g_all: torch.Tensor,
    dst_slots: torch.Tensor,
    last_steps: torch.Tensor,
    track_slots: Optional[torch.Tensor] = None,
    track_steps: Optional[torch.Tensor] = None,
) -> bool:
    """Fast metadata-only check (zero device sync, zero TileLang import) for TileLang all-layer Commit."""
    if (
        ssm_states_all.device.type != "npu"
        or ssm_states_all.ndim != 5
        or rec_k_all.ndim != 5
        or rec_v_all.ndim != 5
        or rec_g_all.ndim != 4
        or dst_slots.ndim != 1
        or last_steps.ndim != 1
    ):
        return False

    dev = ssm_states_all.device
    if not (
        rec_k_all.device == dev
        and rec_v_all.device == dev
        and rec_g_all.device == dev
        and dst_slots.device == dev
        and last_steps.device == dev
    ):
        return False

    if not (
        ssm_states_all.dtype in (torch.bfloat16, torch.float32)
        and rec_k_all.dtype == torch.bfloat16
        and rec_v_all.dtype == torch.bfloat16
        and rec_g_all.dtype == torch.float32
        and dst_slots.dtype in (torch.int32, torch.int64)
        and last_steps.dtype in (torch.int32, torch.int64)
    ):
        return False

    if not (
        ssm_states_all.is_contiguous()
        and rec_k_all.is_contiguous()
        and rec_v_all.is_contiguous()
        and rec_g_all.is_contiguous()
        and dst_slots.is_contiguous()
        and last_steps.is_contiguous()
    ):
        return False

    num_layers, _, nv, d1, d2 = ssm_states_all.shape
    k_ver = rec_k_all.shape[2]
    nk = rec_k_all.shape[3]
    bs = dst_slots.shape[0]
    if (
        d1 != 128
        or d2 != 128
        or not (1 <= k_ver <= 16)
        or nk <= 0
        or nv <= 0
        or nv % nk != 0
        or dst_slots.shape != last_steps.shape
        or rec_k_all.shape[0] != num_layers
        or rec_v_all.shape[0] != num_layers
        or rec_g_all.shape[0] != num_layers
        or rec_k_all.shape[1] < bs
        or rec_v_all.shape[1] < bs
        or rec_g_all.shape[1] < bs
        or rec_v_all.shape[2] != k_ver
        or rec_v_all.shape[3] != nv
        or rec_v_all.shape[4] != 128
        or rec_k_all.shape[4] != 128
        or rec_g_all.shape[2] != k_ver
        or rec_g_all.shape[3] != nv
    ):
        return False

    if track_slots is not None and track_steps is not None:
        return (
            track_slots.device == dev
            and track_steps.device == dev
            and track_slots.dtype in (torch.int32, torch.int64)
            and track_steps.dtype in (torch.int32, torch.int64)
            and track_slots.shape == (bs,)
            and track_steps.shape == (bs,)
            and track_slots.is_contiguous()
            and track_steps.is_contiguous()
        )
    return True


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
        os.environ.get("SGL_NPU_DISABLE_FUSED_GDN_VERIFY_TILELANG", "0") != "1"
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
        return _get_tilelang_mod().fused_gdn_commit(
            ssm_states_all,
            rec_k_all,
            rec_v_all,
            rec_g_all,
            dst_slots,
            last_steps,
            track_slots=track_slots,
            track_steps=track_steps,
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
    return _get_tilelang_mod().fused_gdn_commit(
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
    global _torch_native_fn
    if _torch_native_fn is None:
        from ....implementation.torch_native.attention.gdn.fused_gdn_commit import (
            fused_gdn_commit,
        )

        _torch_native_fn = fused_gdn_commit
    return _torch_native_fn(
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
    ``9 <= k_ver <= 16``), falling back transparently to ``torch_native`` when disabled
    or unavailable. Computes the exact post-accept state
    ``S_last = exp(g_last) * S_0 + sum_{t<=last} exp(g_last - g_t) * v_t @ k_t^T``
    from compact verify records ``(rec_k_all, rec_v_all, rec_g_all)``, optionally
    writing an earlier Radix Cache checkpoint at ``track_steps[b]`` into
    ``ssm_states_all[:, track_slots[b]]`` before overwriting ``dst_slots[b]``.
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
