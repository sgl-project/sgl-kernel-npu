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

from ....utils.device_utils import device_index_of, get_npu_core_counts
from ._common import DTYPE_TO_TL, can_run_fused_gdn_commit, narrow_bounded_int32


@lru_cache(maxsize=64)
def _compile_gdn_commit_kernel(
    nk: int,
    nv: int,
    d: int,
    k_ver: int,
    has_track: bool,
    num_aiv: int,
    ssm_dtype: str = "bfloat16",
):
    G = nv // nk
    VL = 64
    CACHE_K_REGS = k_ver <= 8
    DUAL_UNROLL_2 = k_ver <= 4
    IS_FP32_SSM = ssm_dtype == "float32"
    ROW_TILE = 64 if IS_FP32_SSM else d
    N_TILES = d // ROW_TILE
    L2_LOAD = "NOTALLOC_KEEP"
    L2_STORE = "NOTALLOC_CI"

    def _load_s(buf, r, col, m32):
        if IS_FP32_SSM:
            return S.vld(buf[r, col], "NORM")
        return S.vcvt(S.vld(buf[r, col], "UNPK_B16"), "float32", m32)

    @T.macro
    def _store_s(buf, r, col, val, m32):
        if IS_FP32_SSM:
            S.vsts(buf[r, col], val, m32, "NORM_B32")
        else:
            S.vsts(buf[r, col], S.vcvt(val, "bfloat16", m32), m32, "PK_B32")

    @T.macro
    def run_commit_single_vf(
        s_in,
        s_out,
        rk_ub,
        rv_ub,
        rg_ub,
        v_acc_ub,
        k_f32_ub,
        exp_out_ub,
        last_step_s,
        r_off,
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
                k0_t = S.vcvt(S.vld(rk_ub[t, 0], "UNPK_B16"), "float32", m32)
                k1_t = S.vcvt(S.vld(rk_ub[t, VL], "UNPK_B16"), "float32", m32)
                if CACHE_K_REGS:
                    k0_reg[t] = k0_t
                    k1_reg[t] = k1_t
                else:
                    S.vsts(k_f32_ub[t, 0], k0_t, m32, "NORM_B32")
                    S.vsts(k_f32_ub[t, VL], k1_t, m32, "NORM_B32")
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

            if CACHE_K_REGS:
                s_acc = S.alloc_local((4,), "float32")
                for r in range(0, ROW_TILE, 2):
                    s_acc[0] = S.vmul(_load_s(s_in, r, 0, m32), eg_v, m32)
                    s_acc[1] = S.vmul(_load_s(s_in, r, VL, m32), eg_v, m32)
                    s_acc[2] = S.vmul(_load_s(s_in, r + 1, 0, m32), eg_v, m32)
                    s_acc[3] = S.vmul(_load_s(s_in, r + 1, VL, m32), eg_v, m32)
                    for t in tuple(range(k_ver)):
                        vtA = S.vld(v_acc_ub[t, r_off + r], "BRC_B32")
                        vtB = S.vld(v_acc_ub[t, r_off + r + 1], "BRC_B32")
                        S.vmula(s_acc[0], vtA, k0_reg[t], m32)
                        S.vmula(s_acc[1], vtA, k1_reg[t], m32)
                        S.vmula(s_acc[2], vtB, k0_reg[t], m32)
                        S.vmula(s_acc[3], vtB, k1_reg[t], m32)
                    _store_s(s_out, r, 0, s_acc[0], m32)
                    _store_s(s_out, r, VL, s_acc[1], m32)
                    _store_s(s_out, r + 1, 0, s_acc[2], m32)
                    _store_s(s_out, r + 1, VL, s_acc[3], m32)
            else:
                s_acc = S.alloc_local((8,), "float32")
                for r in range(0, ROW_TILE, 4):
                    s_acc[0] = S.vmul(_load_s(s_in, r, 0, m32), eg_v, m32)
                    s_acc[1] = S.vmul(_load_s(s_in, r, VL, m32), eg_v, m32)
                    s_acc[2] = S.vmul(_load_s(s_in, r + 1, 0, m32), eg_v, m32)
                    s_acc[3] = S.vmul(_load_s(s_in, r + 1, VL, m32), eg_v, m32)
                    s_acc[4] = S.vmul(_load_s(s_in, r + 2, 0, m32), eg_v, m32)
                    s_acc[5] = S.vmul(_load_s(s_in, r + 2, VL, m32), eg_v, m32)
                    s_acc[6] = S.vmul(_load_s(s_in, r + 3, 0, m32), eg_v, m32)
                    s_acc[7] = S.vmul(_load_s(s_in, r + 3, VL, m32), eg_v, m32)
                    for t in range(k_ver):
                        k0v = S.vld(k_f32_ub[t, 0], "NORM")
                        k1v = S.vld(k_f32_ub[t, VL], "NORM")
                        vt0 = S.vld(v_acc_ub[t, r_off + r], "BRC_B32")
                        vt1 = S.vld(v_acc_ub[t, r_off + r + 1], "BRC_B32")
                        S.vmula(s_acc[0], vt0, k0v, m32)
                        S.vmula(s_acc[1], vt0, k1v, m32)
                        S.vmula(s_acc[2], vt1, k0v, m32)
                        S.vmula(s_acc[3], vt1, k1v, m32)
                        vt2 = S.vld(v_acc_ub[t, r_off + r + 2], "BRC_B32")
                        vt3 = S.vld(v_acc_ub[t, r_off + r + 3], "BRC_B32")
                        S.vmula(s_acc[4], vt2, k0v, m32)
                        S.vmula(s_acc[5], vt2, k1v, m32)
                        S.vmula(s_acc[6], vt3, k0v, m32)
                        S.vmula(s_acc[7], vt3, k1v, m32)
                    _store_s(s_out, r, 0, s_acc[0], m32)
                    _store_s(s_out, r, VL, s_acc[1], m32)
                    _store_s(s_out, r + 1, 0, s_acc[2], m32)
                    _store_s(s_out, r + 1, VL, s_acc[3], m32)
                    _store_s(s_out, r + 2, 0, s_acc[4], m32)
                    _store_s(s_out, r + 2, VL, s_acc[5], m32)
                    _store_s(s_out, r + 3, 0, s_acc[6], m32)
                    _store_s(s_out, r + 3, VL, s_acc[7], m32)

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
        k_f32_ub,
        exp_out_ub,
        exp_trk_out_ub,
        last_step_s,
        trk_step_s,
        r_off,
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
                k0_t = S.vcvt(S.vld(rk_ub[t, 0], "UNPK_B16"), "float32", m32)
                k1_t = S.vcvt(S.vld(rk_ub[t, VL], "UNPK_B16"), "float32", m32)
                if CACHE_K_REGS:
                    k0_reg[t] = k0_t
                    k1_reg[t] = k1_t
                else:
                    S.vsts(k_f32_ub[t, 0], k0_t, m32, "NORM_B32")
                    S.vsts(k_f32_ub[t, VL], k1_t, m32, "NORM_B32")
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
                for r in range(0, ROW_TILE, 2):
                    h0 = _load_s(s_in, r, 0, m32)
                    h1 = _load_s(s_in, r, VL, m32)
                    h2 = _load_s(s_in, r + 1, 0, m32)
                    h3 = _load_s(s_in, r + 1, VL, m32)
                    s_acc[0] = S.vmul(h0, eg_v, m32)
                    s_acc[1] = S.vmul(h1, eg_v, m32)
                    s_acc[2] = S.vmul(h2, eg_v, m32)
                    s_acc[3] = S.vmul(h3, eg_v, m32)
                    t_acc[0] = S.vmul(h0, eg_tv, m32)
                    t_acc[1] = S.vmul(h1, eg_tv, m32)
                    t_acc[2] = S.vmul(h2, eg_tv, m32)
                    t_acc[3] = S.vmul(h3, eg_tv, m32)
                    for t in tuple(range(k_ver)):
                        vtA = S.vld(v_acc_ub[t, r_off + r], "BRC_B32")
                        vtB = S.vld(v_acc_ub[t, r_off + r + 1], "BRC_B32")
                        vttA = S.vld(v_trk_ub[t, r_off + r], "BRC_B32")
                        vttB = S.vld(v_trk_ub[t, r_off + r + 1], "BRC_B32")
                        S.vmula(s_acc[0], vtA, k0_reg[t], m32)
                        S.vmula(s_acc[1], vtA, k1_reg[t], m32)
                        S.vmula(s_acc[2], vtB, k0_reg[t], m32)
                        S.vmula(s_acc[3], vtB, k1_reg[t], m32)
                        S.vmula(t_acc[0], vttA, k0_reg[t], m32)
                        S.vmula(t_acc[1], vttA, k1_reg[t], m32)
                        S.vmula(t_acc[2], vttB, k0_reg[t], m32)
                        S.vmula(t_acc[3], vttB, k1_reg[t], m32)
                    _store_s(s_out, r, 0, s_acc[0], m32)
                    _store_s(s_out, r, VL, s_acc[1], m32)
                    _store_s(s_out, r + 1, 0, s_acc[2], m32)
                    _store_s(s_out, r + 1, VL, s_acc[3], m32)
                    _store_s(s_trk, r, 0, t_acc[0], m32)
                    _store_s(s_trk, r, VL, t_acc[1], m32)
                    _store_s(s_trk, r + 1, 0, t_acc[2], m32)
                    _store_s(s_trk, r + 1, VL, t_acc[3], m32)
            elif CACHE_K_REGS:
                s_acc = S.alloc_local((2,), "float32")
                t_acc = S.alloc_local((2,), "float32")
                for r in range(ROW_TILE):
                    h0 = _load_s(s_in, r, 0, m32)
                    h1 = _load_s(s_in, r, VL, m32)
                    s_acc[0] = S.vmul(h0, eg_v, m32)
                    s_acc[1] = S.vmul(h1, eg_v, m32)
                    t_acc[0] = S.vmul(h0, eg_tv, m32)
                    t_acc[1] = S.vmul(h1, eg_tv, m32)
                    for t in tuple(range(k_ver)):
                        vt = S.vld(v_acc_ub[t, r_off + r], "BRC_B32")
                        vtt = S.vld(v_trk_ub[t, r_off + r], "BRC_B32")
                        S.vmula(s_acc[0], vt, k0_reg[t], m32)
                        S.vmula(s_acc[1], vt, k1_reg[t], m32)
                        S.vmula(t_acc[0], vtt, k0_reg[t], m32)
                        S.vmula(t_acc[1], vtt, k1_reg[t], m32)
                    _store_s(s_out, r, 0, s_acc[0], m32)
                    _store_s(s_out, r, VL, s_acc[1], m32)
                    _store_s(s_trk, r, 0, t_acc[0], m32)
                    _store_s(s_trk, r, VL, t_acc[1], m32)
            else:
                s_acc = S.alloc_local((4,), "float32")
                t_acc = S.alloc_local((4,), "float32")
                for r in range(0, ROW_TILE, 2):
                    h0 = _load_s(s_in, r, 0, m32)
                    h1 = _load_s(s_in, r, VL, m32)
                    h2 = _load_s(s_in, r + 1, 0, m32)
                    h3 = _load_s(s_in, r + 1, VL, m32)
                    s_acc[0] = S.vmul(h0, eg_v, m32)
                    s_acc[1] = S.vmul(h1, eg_v, m32)
                    s_acc[2] = S.vmul(h2, eg_v, m32)
                    s_acc[3] = S.vmul(h3, eg_v, m32)
                    t_acc[0] = S.vmul(h0, eg_tv, m32)
                    t_acc[1] = S.vmul(h1, eg_tv, m32)
                    t_acc[2] = S.vmul(h2, eg_tv, m32)
                    t_acc[3] = S.vmul(h3, eg_tv, m32)
                    for t in range(k_ver):
                        k0v = S.vld(k_f32_ub[t, 0], "NORM")
                        k1v = S.vld(k_f32_ub[t, VL], "NORM")
                        vtA = S.vld(v_acc_ub[t, r_off + r], "BRC_B32")
                        vtB = S.vld(v_acc_ub[t, r_off + r + 1], "BRC_B32")
                        S.vmula(s_acc[0], vtA, k0v, m32)
                        S.vmula(s_acc[1], vtA, k1v, m32)
                        S.vmula(s_acc[2], vtB, k0v, m32)
                        S.vmula(s_acc[3], vtB, k1v, m32)
                        vttA = S.vld(v_trk_ub[t, r_off + r], "BRC_B32")
                        vttB = S.vld(v_trk_ub[t, r_off + r + 1], "BRC_B32")
                        S.vmula(t_acc[0], vttA, k0v, m32)
                        S.vmula(t_acc[1], vttA, k1v, m32)
                        S.vmula(t_acc[2], vttB, k0v, m32)
                        S.vmula(t_acc[3], vttB, k1v, m32)
                    _store_s(s_out, r, 0, s_acc[0], m32)
                    _store_s(s_out, r, VL, s_acc[1], m32)
                    _store_s(s_out, r + 1, 0, s_acc[2], m32)
                    _store_s(s_out, r + 1, VL, s_acc[3], m32)
                    _store_s(s_trk, r, 0, t_acc[0], m32)
                    _store_s(s_trk, r, VL, t_acc[1], m32)
                    _store_s(s_trk, r + 1, 0, t_acc[2], m32)
                    _store_s(s_trk, r + 1, VL, t_acc[3], m32)

    @T.prim_func
    def main(
        SSM_in: T.Tensor((T.dynamic("NL"), T.dynamic("NS"), nv, d, d), ssm_dtype),
        SSM_out: T.Tensor((T.dynamic("NL"), T.dynamic("NS"), nv, d, d), ssm_dtype),
        RecK: T.Tensor((T.dynamic("NL"), T.dynamic("MBS"), k_ver, nk, d), "bfloat16"),
        RecV: T.Tensor((T.dynamic("NL"), T.dynamic("MBS"), k_ver, nv, d), "bfloat16"),
        RecG: T.Tensor((T.dynamic("NL"), T.dynamic("MBS"), k_ver, nv), "float32"),
        DstSlots: T.Tensor((T.dynamic("B"),), "int32"),
        LastSteps: T.Tensor((T.dynamic("B"),), "int32"),
        TrackSlots: T.Tensor((T.dynamic("B"),), "int32"),
        TrackSteps: T.Tensor((T.dynamic("B"),), "int32"),
        NL_s: T.int32,
        NS_s: T.int32,
        B_s: T.int32,
    ):
        with T.Kernel(num_aiv) as bx:
            rk_ub = T.alloc_shared((k_ver, d), "bfloat16")
            rv_ub = T.alloc_shared((k_ver, d), "bfloat16")
            rg_ub = T.alloc_shared((VL,), "float32")
            v_acc_ub = T.alloc_shared((k_ver, d), "float32")
            k_f32_ub = T.alloc_shared((1 if CACHE_K_REGS else k_ver, d), "float32")
            exp_out_ub = T.alloc_shared((VL,), "float32")

            # [ROW_TILE, d] is 32 KB for both BF16 (128x128) and FP32 (64x128),
            # giving alias-free 2-stage 3-pipe MTE2 || V || MTE3 overlap in both dtypes.
            s_in = T.alloc_shared((ROW_TILE, d), ssm_dtype)
            s_out = T.alloc_shared((ROW_TILE, d), ssm_dtype)

            if has_track:
                s_trk = T.alloc_shared((ROW_TILE, d), ssm_dtype)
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

            total_tiles = NL_s * B_s * nv * N_TILES
            bnv = B_s * nv
            iters = T.if_then_else(
                bx < total_tiles,
                T.truncdiv(total_tiles - bx + num_aiv - 1, num_aiv),
                0,
            )

            for it in T.Pipelined(iters, num_stages=2):
                tid = bx + it * num_aiv
                hid = tid // N_TILES
                r_off = (tid % N_TILES) * ROW_TILE
                i_l = T.truncdiv(hid, bnv)
                rem = hid - i_l * bnv
                i_b = T.truncdiv(rem, nv)
                i_hv = rem - i_b * nv
                i_kh = i_hv // G

                dst_slot = DstSlots[i_b]
                last_step = LastSteps[i_b]
                if (
                    dst_slot >= 0
                    and dst_slot < NS_s
                    and last_step >= 0
                    and last_step < k_ver
                ):
                    T.copy(
                        SSM_in[i_l, dst_slot, i_hv, r_off : r_off + ROW_TILE, 0:d],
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
                                trk_slot < NS_s,
                                T.if_then_else(
                                    trk_step >= 0,
                                    T.if_then_else(trk_step < k_ver, 1, 0),
                                    0,
                                ),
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
                                k_f32_ub,
                                exp_out_ub,
                                last_step,
                                r_off,
                            )
                            T.copy(
                                s_out,
                                SSM_out[
                                    i_l, dst_slot, i_hv, r_off : r_off + ROW_TILE, 0:d
                                ],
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
                                k_f32_ub,
                                exp_out_ub,
                                exp_trk_out_ub,
                                last_step,
                                trk_step,
                                r_off,
                            )
                            T.copy(
                                s_trk,
                                SSM_out[
                                    i_l, trk_slot, i_hv, r_off : r_off + ROW_TILE, 0:d
                                ],
                                l2_cache_ctrl=L2_STORE,
                            )
                            T.copy(
                                s_out,
                                SSM_out[
                                    i_l, dst_slot, i_hv, r_off : r_off + ROW_TILE, 0:d
                                ],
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
                            k_f32_ub,
                            exp_out_ub,
                            last_step,
                            r_off,
                        )
                        T.copy(
                            s_out,
                            SSM_out[i_l, dst_slot, i_hv, r_off : r_off + ROW_TILE, 0:d],
                            l2_cache_ctrl=L2_STORE,
                        )

    return tilelang.compile(main, target="ascend")


@lru_cache(maxsize=64)
def _compile_gdn_commit_cube_kernel(
    nk: int,
    nv: int,
    d: int,
    k_ver: int,
    has_track: bool,
    num_aic: int,
    ssm_dtype: str = "bfloat16",
):
    """Cube-accelerated 28-AIC + 56-AIV GDN Commit kernel for 9 <= k_ver <= 16.

    Each (AIC, AIV0, AIV1) triad collaborates on one V-head per iteration:
      - AIV0 loads RecV + RecG, computes V_dec = bf16(RecV * exp(g_last - g)) -> vk_l1[0:16]
      - AIV1 loads RecK, zero-pads [k_ver:16] -> vk_l1[16:32]
      - Both AIV0 & AIV1 load SSM_in (64 rows each, NOTALLOC_KEEP)
      - AIC computes dS = V_dec^T @ K ([128, 16] @ [16, 128] -> L0C [128, 128] in 64 cycles)
      - T.dual_copy splits dS to AIV0 (rows 0..63) and AIV1 (rows 64..127)
      - Both AIVs compute S_out = exp(g_last) * S_in + dS (128 vmula cycles) and store
        SSM_out (NOTALLOC_CI), saturating HBM bandwidth even at k_ver=16.
    """
    G = nv // nk
    VL = 64
    K_PAD = 16
    ROWS = d // 2  # 64 rows per AIV
    IS_FP32_SSM = ssm_dtype == "float32"
    L2_LOAD = "NOTALLOC_KEEP"
    L2_STORE = "NOTALLOC_CI"

    def _load_s(buf, r, col, m32):
        if IS_FP32_SSM:
            return S.vld(buf[r, col], "NORM")
        return S.vcvt(S.vld(buf[r, col], "UNPK_B16"), "float32", m32)

    @T.macro
    def _store_s(buf, r, col, val, m32):
        if IS_FP32_SSM:
            S.vsts(buf[r, col], val, m32, "NORM_B32")
        else:
            S.vsts(buf[r, col], S.vcvt(val, "bfloat16", m32), m32, "PK_B32")

    @T.prim_func
    def main(
        SSM_in: T.Tensor((T.dynamic("NL"), T.dynamic("NS"), nv, d, d), ssm_dtype),
        SSM_out: T.Tensor((T.dynamic("NL"), T.dynamic("NS"), nv, d, d), ssm_dtype),
        RecK: T.Tensor((T.dynamic("NL"), T.dynamic("MBS"), k_ver, nk, d), "bfloat16"),
        RecV: T.Tensor((T.dynamic("NL"), T.dynamic("MBS"), k_ver, nv, d), "bfloat16"),
        RecG: T.Tensor((T.dynamic("NL"), T.dynamic("MBS"), k_ver, nv), "float32"),
        DstSlots: T.Tensor((T.dynamic("B"),), "int32"),
        LastSteps: T.Tensor((T.dynamic("B"),), "int32"),
        TrackSlots: T.Tensor((T.dynamic("B"),), "int32"),
        TrackSteps: T.Tensor((T.dynamic("B"),), "int32"),
        NL_s: T.int32,
        NS_s: T.int32,
        B_s: T.int32,
    ):
        with T.MixedKernel(num_aic, sids=2) as (bx, sid):
            # AIC L1 / L0A / L0B / L0C buffers
            vk_l1 = T.alloc_l1((2 * K_PAD, d), "bfloat16")
            lhs_l0a = T.alloc_l0a((d, K_PAD), "bfloat16")
            rhs_l0b = T.alloc_l0b((d, K_PAD), "bfloat16")
            ds_l0c = T.alloc_l0c((d, d), "float32")
            if has_track:
                vtrk_l1 = T.alloc_l1((2 * K_PAD, d), "bfloat16")
                ds_trk_l0c = T.alloc_l0c((d, d), "float32")

            # Per-AIV UB buffers (64 rows per AIV -> 108 KB BF16 / 172 KB FP32)
            rec_in_ub = T.alloc_shared((K_PAD, d), "bfloat16")
            vk_ub = T.alloc_shared((K_PAD, d), "bfloat16")
            rg_ub = T.alloc_shared((VL,), "float32")
            exp_out_ub = T.alloc_shared((VL,), "float32")
            s_in = T.alloc_shared((ROWS, d), ssm_dtype)
            s_out = T.alloc_shared((ROWS, d), ssm_dtype)
            ds_ub = T.alloc_shared((ROWS, d), "float32")
            if has_track:
                vtrk_ub = T.alloc_shared((K_PAD, d), "bfloat16")
                exp_trk_ub = T.alloc_shared((VL,), "float32")
                s_trk = T.alloc_shared((ROWS, d), ssm_dtype)
                ds_trk_ub = T.alloc_shared((ROWS, d), "float32")

            # Zero trailing padding rows [k_ver:16] once before the loop
            if k_ver < K_PAD:
                with T.SimdVF():
                    m32 = S.pset(32, "PAT_ALL")
                    zb = S.vcvt(S.vdup(T.float32(0.0), "float32", m32), "bfloat16", m32)
                    for t in tuple(range(k_ver, K_PAD)):
                        S.vsts(vk_ub[t, 0], zb, m32, "PK_B32")
                        S.vsts(vk_ub[t, VL], zb, m32, "PK_B32")
                        if has_track:
                            S.vsts(vtrk_ub[t, 0], zb, m32, "PK_B32")
                            S.vsts(vtrk_ub[t, VL], zb, m32, "PK_B32")

            total_heads = NL_s * B_s * nv
            bnv = B_s * nv
            iters = T.if_then_else(
                bx < total_heads,
                T.truncdiv(total_heads - bx + num_aic - 1, num_aic),
                0,
            )
            r0 = sid * ROWS

            for it in T.Pipelined(iters, num_stages=2):
                hid = bx + it * num_aic
                i_l = T.truncdiv(hid, bnv)
                rem = hid - i_l * bnv
                i_b = T.truncdiv(rem, nv)
                i_hv = rem - i_b * nv
                i_kh = i_hv // G

                dst_slot = DstSlots[i_b]
                last_step = LastSteps[i_b]
                if (
                    dst_slot >= 0
                    and dst_slot < NS_s
                    and last_step >= 0
                    and last_step < k_ver
                ):
                    if sid == 0:
                        T.copy(
                            RecV[i_l, i_b, 0:k_ver, i_hv, 0:d],
                            rec_in_ub[0:k_ver, 0:d],
                        )
                    else:
                        T.copy(
                            RecK[i_l, i_b, 0:k_ver, i_kh, 0:d],
                            vk_ub[0:k_ver, 0:d],
                        )
                    T.copy(RecG[i_l, i_b, 0:k_ver, i_hv], rg_ub[0:k_ver])
                    T.copy(
                        SSM_in[i_l, dst_slot, i_hv, r0 : r0 + ROWS, 0:d],
                        s_in,
                        l2_cache_ctrl=L2_LOAD,
                    )

                    if has_track:
                        trk_slot = TrackSlots[i_b]
                        trk_step = TrackSteps[i_b]
                        do_trk = T.if_then_else(
                            trk_slot >= 0,
                            T.if_then_else(
                                trk_slot < NS_s,
                                T.if_then_else(
                                    trk_step >= 0,
                                    T.if_then_else(trk_step < k_ver, 1, 0),
                                    0,
                                ),
                                0,
                            ),
                            0,
                        )
                        if sid == 0:
                            with T.SimdVF():
                                m32 = S.pset(32, "PAT_ALL")
                                m_k = S.update_mask(k_ver, 32)
                                m_acc = S.update_mask(last_step + 1, 32)
                                g_last_v = S.vld(rg_ub[last_step], "BRC_B32")
                                neg_big = S.vdup(T.float32(-1e9), "float32", m_k)
                                rg_vec = S.vld(rg_ub[0], "NORM")
                                exp_in = S.vsel(
                                    S.vsub(g_last_v, rg_vec, m_k), neg_big, m_acc
                                )
                                S.vsts(
                                    exp_out_ub[0], S.vexp(exp_in, m_k), m_k, "NORM_B32"
                                )
                                if do_trk != 0:
                                    m_trk = S.update_mask(trk_step + 1, 32)
                                    g_trk_v = S.vld(rg_ub[trk_step], "BRC_B32")
                                    exp_trk_in = S.vsel(
                                        S.vsub(g_trk_v, rg_vec, m_k), neg_big, m_trk
                                    )
                                    S.vsts(
                                        exp_trk_ub[0],
                                        S.vexp(exp_trk_in, m_k),
                                        m_k,
                                        "NORM_B32",
                                    )
                                S.mem_bar("VST_VLD")
                                for t in tuple(range(k_ver)):
                                    rv0 = S.vcvt(
                                        S.vld(rec_in_ub[t, 0], "UNPK_B16"),
                                        "float32",
                                        m32,
                                    )
                                    rv1 = S.vcvt(
                                        S.vld(rec_in_ub[t, VL], "UNPK_B16"),
                                        "float32",
                                        m32,
                                    )
                                    dec_t = S.vld(exp_out_ub[t], "BRC_B32")
                                    S.vsts(
                                        vk_ub[t, 0],
                                        S.vcvt(
                                            S.vmul(rv0, dec_t, m32), "bfloat16", m32
                                        ),
                                        m32,
                                        "PK_B32",
                                    )
                                    S.vsts(
                                        vk_ub[t, VL],
                                        S.vcvt(
                                            S.vmul(rv1, dec_t, m32), "bfloat16", m32
                                        ),
                                        m32,
                                        "PK_B32",
                                    )
                                    if do_trk != 0:
                                        dec_tt = S.vld(exp_trk_ub[t], "BRC_B32")
                                        S.vsts(
                                            vtrk_ub[t, 0],
                                            S.vcvt(
                                                S.vmul(rv0, dec_tt, m32),
                                                "bfloat16",
                                                m32,
                                            ),
                                            m32,
                                            "PK_B32",
                                        )
                                        S.vsts(
                                            vtrk_ub[t, VL],
                                            S.vcvt(
                                                S.vmul(rv1, dec_tt, m32),
                                                "bfloat16",
                                                m32,
                                            ),
                                            m32,
                                            "PK_B32",
                                        )

                        T.dual_copy(vk_ub, vk_l1)
                        T.copy(vk_l1[0:K_PAD, 0:d], lhs_l0a, transpose=True)
                        T.copy(vk_l1[K_PAD : 2 * K_PAD, 0:d], rhs_l0b, transpose=True)
                        T.gemm(
                            lhs_l0a,
                            rhs_l0b,
                            ds_l0c,
                            transpose_B=True,
                            clear_accum=True,
                        )
                        T.dual_copy(ds_l0c, ds_ub)

                        if do_trk != 0:
                            T.dual_copy(vtrk_ub, vtrk_l1)
                            T.copy(vtrk_l1[0:K_PAD, 0:d], lhs_l0a, transpose=True)
                            T.gemm(
                                lhs_l0a,
                                rhs_l0b,
                                ds_trk_l0c,
                                transpose_B=True,
                                clear_accum=True,
                            )
                            T.dual_copy(ds_trk_l0c, ds_trk_ub)

                        with T.SimdVF():
                            m32 = S.pset(32, "PAT_ALL")
                            eg_v = S.vexp(S.vld(rg_ub[last_step], "BRC_B32"), m32)
                            safe_trk_step = T.if_then_else(do_trk != 0, trk_step, 0)
                            eg_tv = S.vexp(S.vld(rg_ub[safe_trk_step], "BRC_B32"), m32)
                            for r in range(ROWS):
                                h0 = _load_s(s_in, r, 0, m32)
                                h1 = _load_s(s_in, r, VL, m32)
                                o0 = S.vadd(
                                    S.vmul(h0, eg_v, m32),
                                    S.vld(ds_ub[r, 0], "NORM"),
                                    m32,
                                )
                                o1 = S.vadd(
                                    S.vmul(h1, eg_v, m32),
                                    S.vld(ds_ub[r, VL], "NORM"),
                                    m32,
                                )
                                _store_s(s_out, r, 0, o0, m32)
                                _store_s(s_out, r, VL, o1, m32)
                                if do_trk != 0:
                                    t0 = S.vadd(
                                        S.vmul(h0, eg_tv, m32),
                                        S.vld(ds_trk_ub[r, 0], "NORM"),
                                        m32,
                                    )
                                    t1 = S.vadd(
                                        S.vmul(h1, eg_tv, m32),
                                        S.vld(ds_trk_ub[r, VL], "NORM"),
                                        m32,
                                    )
                                    _store_s(s_trk, r, 0, t0, m32)
                                    _store_s(s_trk, r, VL, t1, m32)

                        if do_trk != 0:
                            T.copy(
                                s_trk,
                                SSM_out[i_l, trk_slot, i_hv, r0 : r0 + ROWS, 0:d],
                                l2_cache_ctrl=L2_STORE,
                            )
                        T.copy(
                            s_out,
                            SSM_out[i_l, dst_slot, i_hv, r0 : r0 + ROWS, 0:d],
                            l2_cache_ctrl=L2_STORE,
                        )
                    else:
                        if sid == 0:
                            with T.SimdVF():
                                m32 = S.pset(32, "PAT_ALL")
                                m_k = S.update_mask(k_ver, 32)
                                m_acc = S.update_mask(last_step + 1, 32)
                                g_last_v = S.vld(rg_ub[last_step], "BRC_B32")
                                neg_big = S.vdup(T.float32(-1e9), "float32", m_k)
                                rg_vec = S.vld(rg_ub[0], "NORM")
                                exp_in = S.vsel(
                                    S.vsub(g_last_v, rg_vec, m_k), neg_big, m_acc
                                )
                                S.vsts(
                                    exp_out_ub[0], S.vexp(exp_in, m_k), m_k, "NORM_B32"
                                )
                                S.mem_bar("VST_VLD")
                                for t in tuple(range(k_ver)):
                                    dec_t = S.vld(exp_out_ub[t], "BRC_B32")
                                    rv0 = S.vcvt(
                                        S.vld(rec_in_ub[t, 0], "UNPK_B16"),
                                        "float32",
                                        m32,
                                    )
                                    rv1 = S.vcvt(
                                        S.vld(rec_in_ub[t, VL], "UNPK_B16"),
                                        "float32",
                                        m32,
                                    )
                                    S.vsts(
                                        vk_ub[t, 0],
                                        S.vcvt(
                                            S.vmul(rv0, dec_t, m32), "bfloat16", m32
                                        ),
                                        m32,
                                        "PK_B32",
                                    )
                                    S.vsts(
                                        vk_ub[t, VL],
                                        S.vcvt(
                                            S.vmul(rv1, dec_t, m32), "bfloat16", m32
                                        ),
                                        m32,
                                        "PK_B32",
                                    )

                        T.dual_copy(vk_ub, vk_l1)
                        T.copy(vk_l1[0:K_PAD, 0:d], lhs_l0a, transpose=True)
                        T.copy(vk_l1[K_PAD : 2 * K_PAD, 0:d], rhs_l0b, transpose=True)
                        T.gemm(
                            lhs_l0a,
                            rhs_l0b,
                            ds_l0c,
                            transpose_B=True,
                            clear_accum=True,
                        )
                        T.dual_copy(ds_l0c, ds_ub)

                        with T.SimdVF():
                            m32 = S.pset(32, "PAT_ALL")
                            eg_v = S.vexp(S.vld(rg_ub[last_step], "BRC_B32"), m32)
                            for r in range(ROWS):
                                h0 = _load_s(s_in, r, 0, m32)
                                h1 = _load_s(s_in, r, VL, m32)
                                o0 = S.vadd(
                                    S.vmul(h0, eg_v, m32),
                                    S.vld(ds_ub[r, 0], "NORM"),
                                    m32,
                                )
                                o1 = S.vadd(
                                    S.vmul(h1, eg_v, m32),
                                    S.vld(ds_ub[r, VL], "NORM"),
                                    m32,
                                )
                                _store_s(s_out, r, 0, o0, m32)
                                _store_s(s_out, r, VL, o1, m32)

                        T.copy(
                            s_out,
                            SSM_out[i_l, dst_slot, i_hv, r0 : r0 + ROWS, 0:d],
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

    num_layers, num_slots, nv, d, _ = ssm_states_all.shape
    k_ver = int(rec_k_all.shape[2])
    nk = int(rec_k_all.shape[3])
    has_track = track_slots is not None and track_steps is not None

    dst_i32 = narrow_bounded_int32(dst_slots, int(num_slots))
    last_i32 = narrow_bounded_int32(last_steps, k_ver)
    if has_track:
        trk_s_i32 = narrow_bounded_int32(track_slots, int(num_slots))
        trk_t_i32 = narrow_bounded_int32(track_steps, k_ver)
    else:
        trk_s_i32 = dst_i32
        trk_t_i32 = last_i32

    num_aic, num_aiv = get_npu_core_counts(device_index_of(ssm_states_all))
    if k_ver <= 8:
        kernel = _compile_gdn_commit_kernel(
            int(nk),
            int(nv),
            int(d),
            int(k_ver),
            bool(has_track),
            int(num_aiv),
            DTYPE_TO_TL[ssm_states_all.dtype],
        )
    else:
        kernel = _compile_gdn_commit_cube_kernel(
            int(nk),
            int(nv),
            int(d),
            int(k_ver),
            bool(has_track),
            int(num_aic),
            DTYPE_TO_TL[ssm_states_all.dtype],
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
        int(num_slots),
        int(bs),
    )
    return ssm_states_all
