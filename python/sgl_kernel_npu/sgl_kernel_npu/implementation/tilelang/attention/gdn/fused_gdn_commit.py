"""TileLang-Ascend single-launch all-layer GDN SSM Commit operator (Ascend 950 / arch35).

Updates all layers' BF16 SSM states in place from compact verify records
(rec_k_all, rec_v_all, rec_g_all) across all 56 AIVs using a continuous flat
per-V-head 2-stage software-pipelined 3-pipe conveyor belt (MTE2 || SimdVF || MTE3)
with streaming L2 hints (NOTALLOC_KEEP load + NOTALLOC_CI store), register-cached
keys (S.alloc_local), in-VF vectorized decay masking (zero PIPE_S <-> PIPE_V sync),
and 2-row unrolled FP32 outer-product accumulation, achieving ~1.44 TB/s (~99.5% of
Ascend 950PR HiBL 1.0 HBM peak).
"""

from functools import lru_cache
from typing import Optional

import tilelang
import tilelang.ascend.language as T
import torch
from tilelang.ascend.language import simd as S

from .....operators.attention.gdn.fused_gdn_commit import can_run_fused_gdn_commit
from ...utils import get_npu_core_counts
from ._common import device_index_of


@lru_cache(maxsize=64)
def _compile_gdn_commit_kernel(
    nk: int,
    nv: int,
    d: int,
    k_ver: int,
    has_track: bool,
    num_aiv: int,
):
    G = nv // nk
    VL = 64
    CACHE_K_REGS = k_ver <= 8
    DUAL_UNROLL_2 = k_ver <= 4
    L2_LOAD = "NOTALLOC_KEEP"
    L2_STORE = "NOTALLOC_CI"

    @T.macro
    def run_commit_single_vf(
        s_in, s_out, rk_ub, rv_ub, rg_ub, v_acc_ub, exp_out_ub, last_step_s
    ):
        with T.SimdVF():
            m32 = S.pset(32, "PAT_ALL")
            m_k = S.update_mask(k_ver, 32)
            m_acc = S.update_mask(last_step_s + 1, 32)
            g_last_v = S.vld(rg_ub[last_step_s], "BRC_B32")
            neg_big = S.vdup(T.float32(-1e9), "float32", m_k)
            rg_vec = S.vld(rg_ub[0], "NORM")
            exp_in = S.vsel(S.vsub(g_last_v, rg_vec, m_k), neg_big, m_acc)
            eg_v = S.vexp(g_last_v, m32)
            S.vsts(exp_out_ub[0], S.vexp(exp_in, m_k), m_k, "NORM_B32")
            S.mem_bar("VST_VLD")

            if CACHE_K_REGS:
                k0_reg = S.alloc_local((k_ver,), "float32")
                k1_reg = S.alloc_local((k_ver,), "float32")
            for t in tuple(range(k_ver)):
                if CACHE_K_REGS:
                    k0_reg[t] = S.vcvt(S.vld(rk_ub[t, 0], "UNPK_B16"), "float32", m32)
                    k1_reg[t] = S.vcvt(S.vld(rk_ub[t, VL], "UNPK_B16"), "float32", m32)
                dec_t = S.vld(exp_out_ub[t], "BRC_B32")
                v0 = S.vmul(
                    S.vcvt(S.vld(rv_ub[t, 0], "UNPK_B16"), "float32", m32),
                    dec_t,
                    m32,
                )
                v1 = S.vmul(
                    S.vcvt(S.vld(rv_ub[t, VL], "UNPK_B16"), "float32", m32),
                    dec_t,
                    m32,
                )
                S.vsts(v_acc_ub[t, 0], v0, m32, "NORM_B32")
                S.vsts(v_acc_ub[t, VL], v1, m32, "NORM_B32")
            S.mem_bar("VST_VLD")

            s_acc = S.alloc_local((4,), "float32")
            for r in range(0, d, 2):
                s_acc[0] = S.vmul(
                    S.vcvt(S.vld(s_in[r, 0], "UNPK_B16"), "float32", m32), eg_v, m32
                )
                s_acc[1] = S.vmul(
                    S.vcvt(S.vld(s_in[r, VL], "UNPK_B16"), "float32", m32), eg_v, m32
                )
                s_acc[2] = S.vmul(
                    S.vcvt(S.vld(s_in[r + 1, 0], "UNPK_B16"), "float32", m32),
                    eg_v,
                    m32,
                )
                s_acc[3] = S.vmul(
                    S.vcvt(S.vld(s_in[r + 1, VL], "UNPK_B16"), "float32", m32),
                    eg_v,
                    m32,
                )
                for t in tuple(range(k_ver)):
                    vtA = S.vld(v_acc_ub[t, r], "BRC_B32")
                    vtB = S.vld(v_acc_ub[t, r + 1], "BRC_B32")
                    if CACHE_K_REGS:
                        S.vmula(s_acc[0], vtA, k0_reg[t], m32)
                        S.vmula(s_acc[1], vtA, k1_reg[t], m32)
                        S.vmula(s_acc[2], vtB, k0_reg[t], m32)
                        S.vmula(s_acc[3], vtB, k1_reg[t], m32)
                    else:
                        k0v = S.vcvt(S.vld(rk_ub[t, 0], "UNPK_B16"), "float32", m32)
                        k1v = S.vcvt(S.vld(rk_ub[t, VL], "UNPK_B16"), "float32", m32)
                        S.vmula(s_acc[0], vtA, k0v, m32)
                        S.vmula(s_acc[1], vtA, k1v, m32)
                        S.vmula(s_acc[2], vtB, k0v, m32)
                        S.vmula(s_acc[3], vtB, k1v, m32)
                S.vsts(s_out[r, 0], S.vcvt(s_acc[0], "bfloat16", m32), m32, "PK_B32")
                S.vsts(s_out[r, VL], S.vcvt(s_acc[1], "bfloat16", m32), m32, "PK_B32")
                S.vsts(
                    s_out[r + 1, 0], S.vcvt(s_acc[2], "bfloat16", m32), m32, "PK_B32"
                )
                S.vsts(
                    s_out[r + 1, VL], S.vcvt(s_acc[3], "bfloat16", m32), m32, "PK_B32"
                )

    @T.macro
    def run_commit_dual_vf(
        s_in,
        s_out,
        s_trk,
        rk_ub,
        rv_ub,
        rg_ub,
        v_acc_ub,
        v_trk_ub,
        exp_out_ub,
        exp_trk_out_ub,
        last_step_s,
        trk_step_s,
    ):
        with T.SimdVF():
            m32 = S.pset(32, "PAT_ALL")
            m_k = S.update_mask(k_ver, 32)
            m_acc = S.update_mask(last_step_s + 1, 32)
            m_trk = S.update_mask(trk_step_s + 1, 32)
            g_last_v = S.vld(rg_ub[last_step_s], "BRC_B32")
            g_trk_v = S.vld(rg_ub[trk_step_s], "BRC_B32")
            neg_big = S.vdup(T.float32(-1e9), "float32", m_k)
            rg_vec = S.vld(rg_ub[0], "NORM")
            exp_in = S.vsel(S.vsub(g_last_v, rg_vec, m_k), neg_big, m_acc)
            exp_trk_in = S.vsel(S.vsub(g_trk_v, rg_vec, m_k), neg_big, m_trk)
            eg_v = S.vexp(g_last_v, m32)
            eg_tv = S.vexp(g_trk_v, m32)
            S.vsts(exp_out_ub[0], S.vexp(exp_in, m_k), m_k, "NORM_B32")
            S.vsts(exp_trk_out_ub[0], S.vexp(exp_trk_in, m_k), m_k, "NORM_B32")
            S.mem_bar("VST_VLD")

            if CACHE_K_REGS:
                k0_reg = S.alloc_local((k_ver,), "float32")
                k1_reg = S.alloc_local((k_ver,), "float32")
            for t in tuple(range(k_ver)):
                if CACHE_K_REGS:
                    k0_reg[t] = S.vcvt(S.vld(rk_ub[t, 0], "UNPK_B16"), "float32", m32)
                    k1_reg[t] = S.vcvt(S.vld(rk_ub[t, VL], "UNPK_B16"), "float32", m32)
                rv0 = S.vcvt(S.vld(rv_ub[t, 0], "UNPK_B16"), "float32", m32)
                rv1 = S.vcvt(S.vld(rv_ub[t, VL], "UNPK_B16"), "float32", m32)
                dec_t = S.vld(exp_out_ub[t], "BRC_B32")
                dec_tt = S.vld(exp_trk_out_ub[t], "BRC_B32")
                S.vsts(v_acc_ub[t, 0], S.vmul(rv0, dec_t, m32), m32, "NORM_B32")
                S.vsts(v_acc_ub[t, VL], S.vmul(rv1, dec_t, m32), m32, "NORM_B32")
                S.vsts(v_trk_ub[t, 0], S.vmul(rv0, dec_tt, m32), m32, "NORM_B32")
                S.vsts(v_trk_ub[t, VL], S.vmul(rv1, dec_tt, m32), m32, "NORM_B32")
            S.mem_bar("VST_VLD")

            if DUAL_UNROLL_2:
                s_acc = S.alloc_local((4,), "float32")
                t_acc = S.alloc_local((4,), "float32")
                for r in range(0, d, 2):
                    h0 = S.vcvt(S.vld(s_in[r, 0], "UNPK_B16"), "float32", m32)
                    h1 = S.vcvt(S.vld(s_in[r, VL], "UNPK_B16"), "float32", m32)
                    h2 = S.vcvt(S.vld(s_in[r + 1, 0], "UNPK_B16"), "float32", m32)
                    h3 = S.vcvt(S.vld(s_in[r + 1, VL], "UNPK_B16"), "float32", m32)
                    s_acc[0] = S.vmul(h0, eg_v, m32)
                    s_acc[1] = S.vmul(h1, eg_v, m32)
                    s_acc[2] = S.vmul(h2, eg_v, m32)
                    s_acc[3] = S.vmul(h3, eg_v, m32)
                    t_acc[0] = S.vmul(h0, eg_tv, m32)
                    t_acc[1] = S.vmul(h1, eg_tv, m32)
                    t_acc[2] = S.vmul(h2, eg_tv, m32)
                    t_acc[3] = S.vmul(h3, eg_tv, m32)
                    for t in tuple(range(k_ver)):
                        vtA = S.vld(v_acc_ub[t, r], "BRC_B32")
                        vtB = S.vld(v_acc_ub[t, r + 1], "BRC_B32")
                        vttA = S.vld(v_trk_ub[t, r], "BRC_B32")
                        vttB = S.vld(v_trk_ub[t, r + 1], "BRC_B32")
                        S.vmula(s_acc[0], vtA, k0_reg[t], m32)
                        S.vmula(s_acc[1], vtA, k1_reg[t], m32)
                        S.vmula(s_acc[2], vtB, k0_reg[t], m32)
                        S.vmula(s_acc[3], vtB, k1_reg[t], m32)
                        S.vmula(t_acc[0], vttA, k0_reg[t], m32)
                        S.vmula(t_acc[1], vttA, k1_reg[t], m32)
                        S.vmula(t_acc[2], vttB, k0_reg[t], m32)
                        S.vmula(t_acc[3], vttB, k1_reg[t], m32)
                    S.vsts(
                        s_out[r, 0], S.vcvt(s_acc[0], "bfloat16", m32), m32, "PK_B32"
                    )
                    S.vsts(
                        s_out[r, VL], S.vcvt(s_acc[1], "bfloat16", m32), m32, "PK_B32"
                    )
                    S.vsts(
                        s_out[r + 1, 0],
                        S.vcvt(s_acc[2], "bfloat16", m32),
                        m32,
                        "PK_B32",
                    )
                    S.vsts(
                        s_out[r + 1, VL],
                        S.vcvt(s_acc[3], "bfloat16", m32),
                        m32,
                        "PK_B32",
                    )
                    S.vsts(
                        s_trk[r, 0], S.vcvt(t_acc[0], "bfloat16", m32), m32, "PK_B32"
                    )
                    S.vsts(
                        s_trk[r, VL], S.vcvt(t_acc[1], "bfloat16", m32), m32, "PK_B32"
                    )
                    S.vsts(
                        s_trk[r + 1, 0],
                        S.vcvt(t_acc[2], "bfloat16", m32),
                        m32,
                        "PK_B32",
                    )
                    S.vsts(
                        s_trk[r + 1, VL],
                        S.vcvt(t_acc[3], "bfloat16", m32),
                        m32,
                        "PK_B32",
                    )
            else:
                s_acc = S.alloc_local((2,), "float32")
                t_acc = S.alloc_local((2,), "float32")
                for r in range(d):
                    h0 = S.vcvt(S.vld(s_in[r, 0], "UNPK_B16"), "float32", m32)
                    h1 = S.vcvt(S.vld(s_in[r, VL], "UNPK_B16"), "float32", m32)
                    s_acc[0] = S.vmul(h0, eg_v, m32)
                    s_acc[1] = S.vmul(h1, eg_v, m32)
                    t_acc[0] = S.vmul(h0, eg_tv, m32)
                    t_acc[1] = S.vmul(h1, eg_tv, m32)
                    for t in tuple(range(k_ver)):
                        vt = S.vld(v_acc_ub[t, r], "BRC_B32")
                        vtt = S.vld(v_trk_ub[t, r], "BRC_B32")
                        if CACHE_K_REGS:
                            S.vmula(s_acc[0], vt, k0_reg[t], m32)
                            S.vmula(s_acc[1], vt, k1_reg[t], m32)
                            S.vmula(t_acc[0], vtt, k0_reg[t], m32)
                            S.vmula(t_acc[1], vtt, k1_reg[t], m32)
                        else:
                            k0v = S.vcvt(S.vld(rk_ub[t, 0], "UNPK_B16"), "float32", m32)
                            k1v = S.vcvt(
                                S.vld(rk_ub[t, VL], "UNPK_B16"), "float32", m32
                            )
                            S.vmula(s_acc[0], vt, k0v, m32)
                            S.vmula(s_acc[1], vt, k1v, m32)
                            S.vmula(t_acc[0], vtt, k0v, m32)
                            S.vmula(t_acc[1], vtt, k1v, m32)
                    S.vsts(
                        s_out[r, 0], S.vcvt(s_acc[0], "bfloat16", m32), m32, "PK_B32"
                    )
                    S.vsts(
                        s_out[r, VL], S.vcvt(s_acc[1], "bfloat16", m32), m32, "PK_B32"
                    )
                    S.vsts(
                        s_trk[r, 0], S.vcvt(t_acc[0], "bfloat16", m32), m32, "PK_B32"
                    )
                    S.vsts(
                        s_trk[r, VL], S.vcvt(t_acc[1], "bfloat16", m32), m32, "PK_B32"
                    )

    @T.prim_func
    def main(
        SSM_in: T.Tensor((T.dynamic("NL"), T.dynamic("NS"), nv, d, d), "bfloat16"),
        SSM_out: T.Tensor((T.dynamic("NL"), T.dynamic("NS"), nv, d, d), "bfloat16"),
        RecK: T.Tensor((T.dynamic("NL"), T.dynamic("MBS"), k_ver, nk, d), "bfloat16"),
        RecV: T.Tensor((T.dynamic("NL"), T.dynamic("MBS"), k_ver, nv, d), "bfloat16"),
        RecG: T.Tensor((T.dynamic("NL"), T.dynamic("MBS"), k_ver, nv), "float32"),
        DstSlots: T.Tensor((T.dynamic("B"),), "int32"),
        LastSteps: T.Tensor((T.dynamic("B"),), "int32"),
        TrackSlots: T.Tensor((T.dynamic("B"),), "int32"),
        TrackSteps: T.Tensor((T.dynamic("B"),), "int32"),
        NL_s: T.int32,
        B_s: T.int32,
    ):
        with T.Kernel(num_aiv) as bx:
            rk_ub = T.alloc_shared((k_ver, d), "bfloat16")
            rv_ub = T.alloc_shared((k_ver, d), "bfloat16")
            rg_ub = T.alloc_shared((VL,), "float32")
            v_acc_ub = T.alloc_shared((k_ver, d), "float32")
            exp_out_ub = T.alloc_shared((VL,), "float32")

            s_in = T.alloc_shared((d, d), "bfloat16")
            s_out = T.alloc_shared((d, d), "bfloat16")
            if has_track:
                s_trk = T.alloc_shared((d, d), "bfloat16")
                v_trk_ub = T.alloc_shared((k_ver, d), "float32")
                exp_trk_out_ub = T.alloc_shared((VL,), "float32")
                T.annotate_buffer_versions(
                    {
                        s_in: 2,
                        s_out: 2,
                        s_trk: 2,
                        rk_ub: 2,
                        rv_ub: 2,
                        rg_ub: 2,
                    }
                )
            else:
                T.annotate_buffer_versions(
                    {
                        s_in: 2,
                        s_out: 2,
                        rk_ub: 2,
                        rv_ub: 2,
                        rg_ub: 2,
                    }
                )

            total_heads = NL_s * B_s * nv
            bnv = B_s * nv
            iters = T.if_then_else(
                bx < total_heads,
                T.truncdiv(total_heads - bx + num_aiv - 1, num_aiv),
                0,
            )

            for it in T.Pipelined(iters, num_stages=2):
                hid = bx + it * num_aiv
                i_l = T.truncdiv(hid, bnv)
                rem = hid - i_l * bnv
                i_b = T.truncdiv(rem, nv)
                i_hv = rem - i_b * nv
                i_kh = i_hv // G

                dst_slot = DstSlots[i_b]
                last_step = LastSteps[i_b]
                if dst_slot >= 0 and last_step >= 0 and last_step < k_ver:
                    T.copy(
                        SSM_in[i_l, dst_slot, i_hv, 0:d, 0:d],
                        s_in,
                        l2_cache_ctrl=L2_LOAD,
                    )
                    T.copy(RecK[i_l, i_b, 0:k_ver, i_kh, 0:d], rk_ub)
                    T.copy(RecV[i_l, i_b, 0:k_ver, i_hv, 0:d], rv_ub)
                    T.copy(RecG[i_l, i_b, 0:k_ver, i_hv], rg_ub[0:k_ver])

                    if has_track:
                        trk_slot = TrackSlots[i_b]
                        trk_step = TrackSteps[i_b]
                        do_trk = T.if_then_else(
                            trk_slot >= 0,
                            T.if_then_else(
                                trk_step >= 0,
                                T.if_then_else(trk_step < k_ver, 1, 0),
                                0,
                            ),
                            0,
                        )
                        if do_trk == 0:
                            run_commit_single_vf(
                                s_in,
                                s_out,
                                rk_ub,
                                rv_ub,
                                rg_ub,
                                v_acc_ub,
                                exp_out_ub,
                                last_step,
                            )
                            T.copy(
                                s_out,
                                SSM_out[i_l, dst_slot, i_hv, 0:d, 0:d],
                                l2_cache_ctrl=L2_STORE,
                            )
                        else:
                            run_commit_dual_vf(
                                s_in,
                                s_out,
                                s_trk,
                                rk_ub,
                                rv_ub,
                                rg_ub,
                                v_acc_ub,
                                v_trk_ub,
                                exp_out_ub,
                                exp_trk_out_ub,
                                last_step,
                                trk_step,
                            )
                            T.copy(
                                s_trk,
                                SSM_out[i_l, trk_slot, i_hv, 0:d, 0:d],
                                l2_cache_ctrl=L2_STORE,
                            )
                            T.copy(
                                s_out,
                                SSM_out[i_l, dst_slot, i_hv, 0:d, 0:d],
                                l2_cache_ctrl=L2_STORE,
                            )
                    else:
                        run_commit_single_vf(
                            s_in,
                            s_out,
                            rk_ub,
                            rv_ub,
                            rg_ub,
                            v_acc_ub,
                            exp_out_ub,
                            last_step,
                        )
                        T.copy(
                            s_out,
                            SSM_out[i_l, dst_slot, i_hv, 0:d, 0:d],
                            l2_cache_ctrl=L2_STORE,
                        )

    return tilelang.compile(main, target="ascend")


def fused_gdn_commit(
    ssm_states_all: torch.Tensor,
    rec_k_all: torch.Tensor,
    rec_v_all: torch.Tensor,
    rec_g_all: torch.Tensor,
    dst_slots: torch.Tensor,
    last_steps: torch.Tensor,
    track_slots: Optional[torch.Tensor] = None,
    track_steps: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Single-launch all-layer 56-AIV pipelined in-place SSM state commit."""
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
        raise ValueError("Inputs do not satisfy TileLang fused_gdn_commit constraints")

    bs = int(dst_slots.shape[0])
    if bs == 0:
        return ssm_states_all

    num_layers, _, nv, d, _ = ssm_states_all.shape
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

    _, num_aiv = get_npu_core_counts(device_index_of(ssm_states_all))
    kernel = _compile_gdn_commit_kernel(
        int(nk),
        int(nv),
        int(d),
        int(k_ver),
        bool(has_track),
        int(num_aiv),
    )
    kernel(
        ssm_states_all,
        ssm_states_all,
        rec_k_all,
        rec_v_all,
        rec_g_all,
        dst_i32,
        last_i32,
        trk_s_i32,
        trk_t_i32,
        int(num_layers),
        int(bs),
    )
    return ssm_states_all
