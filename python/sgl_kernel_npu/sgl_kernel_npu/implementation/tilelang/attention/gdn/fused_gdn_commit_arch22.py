"""TileLang-MLIR-Ascend (target="npuir") single-launch all-layer GDN SSM Commit for Ascend 910B (arch22)."""

from functools import lru_cache
from typing import Optional

import torch

from .....operators.attention.gdn.fused_gdn_commit import can_run_fused_gdn_commit
from ._npuir_common import (
    DTYPE_TO_TL,
    CachedNpuirKernel,
    compile_npuir_kernel_isolated,
    get_arch22_aiv_count,
)

_D = 128
_TILE_V = 32
_NUM_TILES_V = _D // _TILE_V


def _build_gdn_commit_arch22_jit(
    nk: int,
    nv: int,
    k_ver: int,
    has_track: bool,
    ssm_dtype: str,
    num_cores: int,
):
    import tilelang
    import tilelang.language as T

    g_ratio = nv // nk

    @tilelang.jit(target="npuir")
    def kernel_factory():
        num_layers = T.symbolic("num_layers")
        num_slots = T.symbolic("num_slots")
        rec_bs = T.symbolic("rec_bs")
        bs = T.symbolic("bs")

        @T.prim_func
        def main(
            ssm_states_all: T.Tensor[(num_layers, num_slots, nv, _D, _D), ssm_dtype],
            rec_k_all: T.Tensor[(num_layers, rec_bs, k_ver, nk, _D), "bfloat16"],
            rec_v_all: T.Tensor[(num_layers, rec_bs, k_ver, nv, _D), "bfloat16"],
            rec_g_all: T.Tensor[(num_layers, rec_bs, k_ver, nv), "float32"],
            dst_slots: T.Tensor[(bs,), "int32"],
            last_steps: T.Tensor[(bs,), "int32"],
            track_slots: T.Tensor[(bs,), "int32"],
            track_steps: T.Tensor[(bs,), "int32"],
        ):
            with T.Kernel(num_cores, is_npu=True) as (cid, _):
                s_orig_f32 = T.alloc_ub((_TILE_V, _D), "float32")
                s_out_f32 = T.alloc_ub((_TILE_V if has_track else 1, _D), "float32")
                tmp_2d = T.alloc_ub((_TILE_V, _D), "float32")
                k_brc = T.alloc_ub((_TILE_V, _D), "float32")
                s_bf16 = T.alloc_ub((_TILE_V, _D), "bfloat16")

                k_1d_bf16 = T.alloc_ub((1, _D), "bfloat16")
                v_1d_bf16 = T.alloc_ub((1, _D), "bfloat16")
                k_1d_f32 = T.alloc_ub((1, _D), "float32")
                v_1d_f32 = T.alloc_ub((1, _D), "float32")
                k_all = T.alloc_ub((k_ver, _D), "float32")
                v_all = T.alloc_ub((k_ver, _D), "float32")
                g_all = T.alloc_ub((k_ver, 1), "float32")
                dec_main_arr = T.alloc_ub((k_ver, 1), "float32")
                dec_trk_arr = T.alloc_ub((k_ver, 1), "float32")
                eg_trk_1 = T.alloc_ub((1, 1), "float32")
                v_tile = T.alloc_ub((_TILE_V, 1), "float32")
                sc_1 = T.alloc_ub((1, 1), "float32")

                total_tasks = num_layers * bs * nv
                num_iters = (total_tasks + num_cores - 1) // num_cores
                for it in T.serial(num_iters):
                    tid = cid + it * num_cores
                    if tid < total_tasks:
                        hv = tid % nv
                        tmp_idx = tid // nv
                        b = tmp_idx % bs
                        layer = tmp_idx // bs
                        hk = hv // g_ratio

                        dst_slot = dst_slots[b]
                        last_step = last_steps[b]

                        if (dst_slot >= 0) and (last_step >= 0) and (last_step < k_ver):
                            trk_slot = track_slots[b]
                            trk_step = track_steps[b]
                            do_trk = (
                                has_track
                                and (trk_slot >= 0)
                                and (trk_step >= 0)
                                and (trk_step < k_ver)
                            )

                            # Hoist per-step K/V/G loads & exp decays once per (layer, b, hv)
                            for t in T.serial(k_ver):
                                T.copy(rec_k_all[layer, b, t, hk, 0], k_1d_bf16)
                                T.npuir_cast(k_1d_bf16, k_1d_f32)
                                T.copy(k_1d_f32, k_all[t, 0])

                                T.copy(rec_v_all[layer, b, t, hv, 0], v_1d_bf16)
                                T.npuir_cast(v_1d_bf16, v_1d_f32)
                                T.copy(v_1d_f32, v_all[t, 0])

                                g_all[t, 0] = rec_g_all[layer, b, t, hv]

                            g_last = g_all[last_step, 0]
                            sc_1[0, 0] = g_last
                            T.npuir_exp(sc_1, sc_1)
                            eg_main = sc_1[0, 0]
                            for t in T.serial(last_step + 1):
                                sc_1[0, 0] = g_last - g_all[t, 0]
                                T.npuir_exp(sc_1, sc_1)
                                dec_main_arr[t, 0] = sc_1[0, 0]

                            if do_trk:
                                g_trk = g_all[trk_step, 0]
                                sc_1[0, 0] = g_trk
                                T.npuir_exp(sc_1, sc_1)
                                eg_trk_1[0, 0] = sc_1[0, 0]
                                for t in T.serial(trk_step + 1):
                                    sc_1[0, 0] = g_trk - g_all[t, 0]
                                    T.npuir_exp(sc_1, sc_1)
                                    dec_trk_arr[t, 0] = sc_1[0, 0]

                            for tv in T.serial(_NUM_TILES_V):
                                row0 = tv * _TILE_V
                                if ssm_dtype == "bfloat16":
                                    T.copy(
                                        ssm_states_all[layer, dst_slot, hv, row0, 0],
                                        s_bf16,
                                    )
                                    T.npuir_cast(s_bf16, s_orig_f32)
                                else:
                                    T.copy(
                                        ssm_states_all[layer, dst_slot, hv, row0, 0],
                                        s_orig_f32,
                                    )

                                if has_track:
                                    T.npuir_mul(s_orig_f32, eg_main, s_out_f32)
                                    for t in T.serial(last_step + 1):
                                        dec_t = dec_main_arr[t, 0]
                                        T.copy(k_all[t, 0], k_1d_f32)
                                        T.npuir_brc(k_1d_f32, k_brc)
                                        T.copy(v_all[t, row0 : row0 + _TILE_V], v_tile)
                                        T.npuir_mul(v_tile, dec_t, v_tile)
                                        T.npuir_brc(v_tile, tmp_2d)
                                        T.npuir_mul(tmp_2d, k_brc, tmp_2d)
                                        T.npuir_add(s_out_f32, tmp_2d, s_out_f32)

                                    if ssm_dtype == "bfloat16":
                                        T.npuir_cast(s_out_f32, s_bf16)
                                        T.copy(
                                            s_bf16,
                                            ssm_states_all[
                                                layer, dst_slot, hv, row0, 0
                                            ],
                                        )
                                    else:
                                        T.copy(
                                            s_out_f32,
                                            ssm_states_all[
                                                layer, dst_slot, hv, row0, 0
                                            ],
                                        )

                                    if do_trk:
                                        eg_trk_val = eg_trk_1[0, 0]
                                        T.npuir_mul(s_orig_f32, eg_trk_val, s_out_f32)
                                        for t in T.serial(trk_step + 1):
                                            dec_t = dec_trk_arr[t, 0]
                                            T.copy(k_all[t, 0], k_1d_f32)
                                            T.npuir_brc(k_1d_f32, k_brc)
                                            T.copy(
                                                v_all[t, row0 : row0 + _TILE_V], v_tile
                                            )
                                            T.npuir_mul(v_tile, dec_t, v_tile)
                                            T.npuir_brc(v_tile, tmp_2d)
                                            T.npuir_mul(tmp_2d, k_brc, tmp_2d)
                                            T.npuir_add(s_out_f32, tmp_2d, s_out_f32)

                                        if ssm_dtype == "bfloat16":
                                            T.npuir_cast(s_out_f32, s_bf16)
                                            T.copy(
                                                s_bf16,
                                                ssm_states_all[
                                                    layer, trk_slot, hv, row0, 0
                                                ],
                                            )
                                        else:
                                            T.copy(
                                                s_out_f32,
                                                ssm_states_all[
                                                    layer, trk_slot, hv, row0, 0
                                                ],
                                            )
                                else:
                                    T.npuir_mul(s_orig_f32, eg_main, s_orig_f32)
                                    for t in T.serial(last_step + 1):
                                        dec_t = dec_main_arr[t, 0]
                                        T.copy(k_all[t, 0], k_1d_f32)
                                        T.npuir_brc(k_1d_f32, k_brc)
                                        T.copy(v_all[t, row0 : row0 + _TILE_V], v_tile)
                                        T.npuir_mul(v_tile, dec_t, v_tile)
                                        T.npuir_brc(v_tile, tmp_2d)
                                        T.npuir_mul(tmp_2d, k_brc, tmp_2d)
                                        T.npuir_add(s_orig_f32, tmp_2d, s_orig_f32)

                                    if ssm_dtype == "bfloat16":
                                        T.npuir_cast(s_orig_f32, s_bf16)
                                        T.copy(
                                            s_bf16,
                                            ssm_states_all[
                                                layer, dst_slot, hv, row0, 0
                                            ],
                                        )
                                    else:
                                        T.copy(
                                            s_orig_f32,
                                            ssm_states_all[
                                                layer, dst_slot, hv, row0, 0
                                            ],
                                        )

        return main

    return kernel_factory()


@lru_cache(maxsize=64)
def _compile_gdn_commit_arch22(
    nk: int,
    nv: int,
    k_ver: int,
    has_track: bool,
    ssm_dtype: str,
    num_cores: int,
    device_idx: int,
) -> CachedNpuirKernel:
    return compile_npuir_kernel_isolated(
        __name__,
        "_build_gdn_commit_arch22_jit",
        dict(
            nk=nk,
            nv=nv,
            k_ver=k_ver,
            has_track=has_track,
            ssm_dtype=ssm_dtype,
            num_cores=num_cores,
        ),
        num_cores,
        device_idx,
    )


def fused_gdn_commit_arch22(
    ssm_states_all: torch.Tensor,
    rec_k_all: torch.Tensor,
    rec_v_all: torch.Tensor,
    rec_g_all: torch.Tensor,
    dst_slots: torch.Tensor,
    last_steps: torch.Tensor,
    track_slots: Optional[torch.Tensor] = None,
    track_steps: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Single-launch all-layer in-place GDN SSM Commit on Ascend 910B (arch22)."""
    if not can_run_fused_gdn_commit(
        ssm_states_all,
        rec_k_all,
        rec_v_all,
        rec_g_all,
        dst_slots,
        last_steps,
        track_slots=track_slots,
        track_steps=track_steps,
    ):
        raise ValueError(
            "Inputs do not satisfy TileLang arch22 fused_gdn_commit constraints"
        )

    bs = int(dst_slots.shape[0])
    if bs == 0:
        return ssm_states_all

    num_layers, num_slots, nv, _, _ = ssm_states_all.shape
    rec_bs = int(rec_k_all.shape[1])
    k_ver = int(rec_k_all.shape[2])
    nk = int(rec_k_all.shape[3])
    has_track = track_slots is not None and track_steps is not None

    dst_i32 = dst_slots if dst_slots.dtype == torch.int32 else dst_slots.to(torch.int32)
    last_i32 = (
        last_steps if last_steps.dtype == torch.int32 else last_steps.to(torch.int32)
    )
    if has_track:
        trk_s_i32 = (
            track_slots
            if track_slots.dtype == torch.int32
            else track_slots.to(torch.int32)
        )
        trk_t_i32 = (
            track_steps
            if track_steps.dtype == torch.int32
            else track_steps.to(torch.int32)
        )
    else:
        trk_s_i32 = dst_i32
        trk_t_i32 = last_i32

    num_cores = get_arch22_aiv_count()
    kernel = _compile_gdn_commit_arch22(
        nk,
        nv,
        k_ver,
        has_track,
        DTYPE_TO_TL[ssm_states_all.dtype],
        num_cores,
        int(
            ssm_states_all.device.index
            if ssm_states_all.device.index is not None
            else torch.npu.current_device()
        ),
    )
    kernel.launch(
        ssm_states_all,
        rec_k_all,
        rec_v_all,
        rec_g_all,
        dst_i32,
        last_i32,
        trk_s_i32,
        trk_t_i32,
    )
    return ssm_states_all
