"""TileLang-Ascend fused 3-in-1 GDN Speculative Verify + Gated RMSNorm (Ascend 950 / arch35).

Fuses the entire speculative verify Gated DeltaNet block (k_ver in [2, 4], G in [1, 4])
into ONE MixedKernel (28 AIC + 56 AIV) with a 3-stage cross-core software pipeline:
  1. Depthwise causal Conv1d (kernel=4, SiLU) across K_VER tokens + 3-DMA ConvState shift
  2. Q/K L2 normalization + cumulative log-decay (RecG) + beta = sigmoid(b)
  3. Single 64-lane batched S.vexp + zero-membar SSA-register WY inverse T = (I + L)^{-1}
  4. Pipelined Cube GEMM (28 AIC) streaming SSMState with NOTALLOC_KEEP into zero-origin L0C
     overlapped with AIV Phase2b/RMSNorm(step-2) and Phase1/WY(step), with per-block exact
     iteration counts (zero tail-wave idle AIC HBM traffic)
  5. Register-resident vnew + hardware SFU division (precision="ftz_true") + fused Gated
     RMSNorm output: RMSNorm(o, norm_weight, norm_eps) * gate(z) (silu/swish/sigmoid)
  6. Compact verify records (RecK, RecV, RecG) and Out/ConvState stored with NORMAL_FV L2
     policy (eliminating sub-cache-line NOTALLOC_CI write invalidation stalls on RecG)
"""

from functools import lru_cache
from typing import Optional

import tilelang
import tilelang.ascend.language as T
import torch
from tilelang.ascend.language import simd as S

from .....operators.attention.gdn.fused_gdn_verify_rmsnorm import (
    can_run_fused_gdn_verify_rmsnorm,
)
from ...utils import get_npu_core_counts
from ._common import DTYPE_TO_TL, device_index_of, normalize_activation


@lru_cache(maxsize=64)
def _compile_gdn_verify_rmsnorm_kernel(
    nk: int,
    nv: int,
    d: int,
    k_ver: int,
    win_len: int,
    num_aic: int,
    alog_dtype: str,
    dt_bias_dtype: str,
    norm_w_dtype: str,
    gate_act: str,
):
    G = nv // nk
    VL = 64
    NUM_AIV = num_aic * 2
    BR = (((G + 1) * k_ver) + 15) // 16 * 16
    Q_ROW0 = G * k_ver
    Q_DIM = nk * d
    K_DIM = nk * d
    V_DIM = nv * d
    QKV_DIM = Q_DIM + K_DIM + V_DIM
    QKVZ_DIM = QKV_DIM + V_DIM
    GD = G * d
    INV_D = 1.0 / float(d)
    N_STRICT = (k_ver * (k_ver - 1)) // 2
    PER_HEAD_EXP = (
        k_ver + N_STRICT
    )  # G <= 4, k_ver <= 4 => G * PER_HEAD_EXP <= 40 <= VL
    L2_LOAD = "NOTALLOC_KEEP"
    L2_STORE = "NORMAL_FV"

    @T.prim_func
    def main(
        QKVZ: T.Tensor((T.dynamic("BT"), QKVZ_DIM), "bfloat16"),
        BA: T.Tensor((T.dynamic("BT"), 2 * nv), "bfloat16"),
        ConvW: T.Tensor((4, QKV_DIM), "bfloat16"),
        ConvState: T.Tensor((T.dynamic("NS"), win_len, QKV_DIM), "bfloat16"),
        SSMState: T.Tensor((T.dynamic("NS"), nv, d, d), "bfloat16"),
        CacheIdx: T.Tensor((T.dynamic("B"),), "int32"),
        QSL: T.Tensor((T.dynamic("BP1"),), "int32"),
        ALog: T.Tensor((nv,), alog_dtype),
        DtBias: T.Tensor((nv,), dt_bias_dtype),
        NormW: T.Tensor((d,), norm_w_dtype),
        Out: T.Tensor((T.dynamic("BT_O"), V_DIM), "bfloat16"),
        RecK: T.Tensor((T.dynamic("MBS"), k_ver, nk, d), "bfloat16"),
        RecV: T.Tensor((T.dynamic("MBS"), k_ver, V_DIM), "bfloat16"),
        RecG: T.Tensor((T.dynamic("MBS"), k_ver, nv), "float32"),
        B_s: T.int32,
        has_qsl: T.int32,
        scale_s: T.float32,
        l2_eps_s: T.float32,
        norm_eps_s: T.float32,
    ):
        with T.MixedKernel(num_aic, sids=2) as (bx, sid):
            # Cube L1 / L0A / L0B / L0C buffers
            wq_l1_0 = T.alloc_l1((2 * BR, d), "bfloat16")
            wq_l1_1 = T.alloc_l1((2 * BR, d), "bfloat16")
            h0_l1_0 = T.alloc_l1((d, d), "bfloat16")
            h0_l1_1 = T.alloc_l1((d, d), "bfloat16")
            wq_l0a_0 = T.alloc_l0a((BR, d), "bfloat16")
            wq_l0a_1 = T.alloc_l0a((BR, d), "bfloat16")
            h0_l0b = T.alloc_l0b((d, d), "bfloat16")
            out0_l0cs = [T.alloc_l0c((BR, d), "float32") for _ in range(G)]
            out1_l0cs = [T.alloc_l0c((BR, d), "float32") for _ in range(G)]

            # Per-AIV UB buffers
            nw_ub = T.alloc_shared((d,), norm_w_dtype)
            T.copy(NormW[0:d], nw_ub)

            q_win_ub = T.alloc_shared((3 + k_ver, d), "bfloat16")
            k_win_ub = T.alloc_shared((3 + k_ver, d), "bfloat16")
            v_win_ub = T.alloc_shared((3 + k_ver, GD), "bfloat16")
            cwq_ub = T.alloc_shared((4, d), "bfloat16")
            cwk_ub = T.alloc_shared((4, d), "bfloat16")
            cwv_ub = T.alloc_shared((4, GD), "bfloat16")

            b_ub = T.alloc_shared((k_ver, VL), "bfloat16")
            a_ub = T.alloc_shared((k_ver, VL), "bfloat16")
            alog_ub = T.alloc_shared((VL,), alog_dtype)
            dtb_ub = T.alloc_shared((VL,), dt_bias_dtype)

            q_ub = T.alloc_shared((k_ver, d), "float32")
            k_ub = T.alloc_shared((k_ver, d), "float32")
            rk_ub = T.alloc_shared((k_ver, d), "bfloat16")
            v_ub = T.alloc_shared((k_ver, GD), "float32")
            gc_ub = T.alloc_shared((k_ver, VL), "float32")
            beta_ub = T.alloc_shared((k_ver, VL), "float32")
            kkt_ub = T.alloc_shared((k_ver, k_ver), "float32")
            qkt_ub = T.alloc_shared((k_ver, k_ver), "float32")
            exp_in_ub = T.alloc_shared((VL,), "float32")
            exp_out_ub = T.alloc_shared((VL,), "float32")

            # 2-slot ping-pong AIV buffers surviving from Phase1(step) -> Phase2b(step)
            z_pp = T.alloc_shared((2, k_ver, GD), "bfloat16")
            u_pp = T.alloc_shared((2, G, k_ver, d), "float32")
            A_pp = T.alloc_shared((2, G, k_ver, k_ver), "float32")
            eg_pp = T.alloc_shared((2, G, k_ver), "float32")

            wq_ub = T.alloc_shared((BR, d), "bfloat16")
            whqh_all_ub = T.alloc_shared((G, BR, d), "float32")

            rv_ub = T.alloc_shared((k_ver, GD), "bfloat16")
            y_ub = T.alloc_shared((k_ver, GD), "bfloat16")

            with T.SimdVF():
                m32 = S.pset(32, "PAT_ALL")
                zb = S.vcvt(S.vdup(T.float32(0.0), "float32", m32), "bfloat16", m32)
                for rr in range(BR):
                    S.vsts(wq_ub[rr, 0], zb, m32, "PK_B32")
                    S.vsts(wq_ub[rr, VL], zb, m32, "PK_B32")

            total_groups = B_s * nk
            # Exact per-block iteration count eliminates wasted tail-wave AIC HBM traffic
            # while keeping each (AIC, AIV0, AIV1) triad's intra-core sync 100% matched.
            iters = T.if_then_else(
                bx * 2 < total_groups,
                T.truncdiv(total_groups - bx * 2 + NUM_AIV - 1, NUM_AIV),
                0,
            )
            n_steps = T.if_then_else(iters > 0, iters + 2, 0)

            for step in T.serial(n_steps):
                # ================= STEP 1 (AIC): Cube GEMMs for it = step - 1 =================
                if step >= 1 and step <= iters:
                    it_c = step - 1
                    gid0_c = bx * 2 + it_c * NUM_AIV
                    gid1_c = gid0_c + 1
                    b0_c = T.min(T.truncdiv(gid0_c, nk), B_s - 1)
                    hk0_c = gid0_c % nk
                    sl0_raw = CacheIdx[b0_c]
                    sl0_c = T.if_then_else(
                        gid0_c < total_groups,
                        T.if_then_else(sl0_raw >= 0, sl0_raw, 0),
                        0,
                    )

                    b1_c = T.min(T.truncdiv(gid1_c, nk), B_s - 1)
                    hk1_c = gid1_c % nk
                    sl1_raw = CacheIdx[b1_c]
                    sl1_c = T.if_then_else(
                        gid1_c < total_groups,
                        T.if_then_else(sl1_raw >= 0, sl1_raw, 0),
                        0,
                    )

                    if (it_c & 1) == 0:
                        T.copy(wq_l1_0[0:BR, 0:d], wq_l0a_0)
                        T.copy(wq_l1_0[BR : 2 * BR, 0:d], wq_l0a_1)
                    else:
                        T.copy(wq_l1_1[0:BR, 0:d], wq_l0a_0)
                        T.copy(wq_l1_1[BR : 2 * BR, 0:d], wq_l0a_1)

                    for g in tuple(range(G)):
                        T.copy(
                            SSMState[sl0_c, hk0_c * G + g, 0:d, 0:d],
                            h0_l1_0,
                            l2_cache_ctrl=L2_LOAD,
                        )
                        T.copy(h0_l1_0, h0_l0b)
                        T.gemm(
                            wq_l0a_0,
                            h0_l0b,
                            out0_l0cs[g],
                            transpose_B=True,
                            clear_accum=True,
                        )

                        T.copy(
                            SSMState[sl1_c, hk1_c * G + g, 0:d, 0:d],
                            h0_l1_1,
                            l2_cache_ctrl=L2_LOAD,
                        )
                        T.copy(h0_l1_1, h0_l0b)
                        T.gemm(
                            wq_l0a_1,
                            h0_l0b,
                            out1_l0cs[g],
                            transpose_B=True,
                            clear_accum=True,
                        )

                # ================= STEP 2A (AIV): Post-GEMM + RMSNorm + Stores (step - 2) =================
                if step >= 2:
                    it_e = step - 2
                    pp_e = it_e & 1
                    gid_e = bx * 2 + it_e * NUM_AIV + sid
                    if gid_e < total_groups:
                        b_e = T.truncdiv(gid_e, nk)
                        hk_e = gid_e % nk
                        hv0_e = hk_e * G
                        tok0_e = b_e * k_ver
                        sl_e = CacheIdx[b_e]
                        vld_e = T.if_then_else(
                            has_qsl != 0,
                            T.if_then_else(
                                sl_e >= 0,
                                T.if_then_else(QSL[b_e + 1] > QSL[b_e], 1, 0),
                                0,
                            ),
                            T.if_then_else(sl_e >= 0, 1, 0),
                        )
                        if vld_e == 1:
                            with T.SimdVF():
                                m32 = S.pset(32, "PAT_ALL")
                                one = S.vdup(T.float32(1.0), "float32", m32)
                                if norm_w_dtype == "bfloat16":
                                    nw0 = S.vcvt(
                                        S.vld(nw_ub[0], "UNPK_B16"), "float32", m32
                                    )
                                    nw1 = S.vcvt(
                                        S.vld(nw_ub[VL], "UNPK_B16"), "float32", m32
                                    )
                                else:
                                    nw0 = S.vld(nw_ub[0], "NORM")
                                    nw1 = S.vld(nw_ub[VL], "NORM")
                                o_acc = S.alloc_local((2,), "float32")
                                vn0_reg = S.alloc_local((k_ver,), "float32")
                                vn1_reg = S.alloc_local((k_ver,), "float32")
                                for gi in tuple(range(G)):
                                    base_v = gi * d
                                    for t in tuple(range(k_ver)):
                                        vn0 = S.vsub(
                                            S.vld(u_pp[pp_e, gi, t, 0], "NORM"),
                                            S.vld(
                                                whqh_all_ub[gi, gi * k_ver + t, 0],
                                                "NORM",
                                            ),
                                            m32,
                                        )
                                        vn1 = S.vsub(
                                            S.vld(u_pp[pp_e, gi, t, VL], "NORM"),
                                            S.vld(
                                                whqh_all_ub[gi, gi * k_ver + t, VL],
                                                "NORM",
                                            ),
                                            m32,
                                        )
                                        vn0_reg[t] = vn0
                                        vn1_reg[t] = vn1
                                        S.vsts(
                                            rv_ub[t, base_v],
                                            S.vcvt(vn0, "bfloat16", m32),
                                            m32,
                                            "PK_B32",
                                        )
                                        S.vsts(
                                            rv_ub[t, base_v + VL],
                                            S.vcvt(vn1, "bfloat16", m32),
                                            m32,
                                            "PK_B32",
                                        )
                                    for t in tuple(range(k_ver)):
                                        eg_t = S.vld(eg_pp[pp_e, gi, t], "BRC_B32")
                                        o_acc[0] = S.vmul(
                                            S.vld(
                                                whqh_all_ub[gi, Q_ROW0 + t, 0], "NORM"
                                            ),
                                            eg_t,
                                            m32,
                                        )
                                        o_acc[1] = S.vmul(
                                            S.vld(
                                                whqh_all_ub[gi, Q_ROW0 + t, VL], "NORM"
                                            ),
                                            eg_t,
                                            m32,
                                        )
                                        for j_t in tuple(range(t + 1)):
                                            aij = S.vld(
                                                A_pp[pp_e, gi, t, j_t], "BRC_B32"
                                            )
                                            S.vmula(o_acc[0], vn0_reg[j_t], aij, m32)
                                            S.vmula(o_acc[1], vn1_reg[j_t], aij, m32)
                                        o0 = S.vmuls(o_acc[0], scale_s, m32)
                                        o1 = S.vmuls(o_acc[1], scale_s, m32)
                                        sq = S.vcadd(
                                            S.vadd(
                                                S.vmul(o0, o0, m32),
                                                S.vmul(o1, o1, m32),
                                                m32,
                                            ),
                                            m32,
                                        )
                                        var = S.vadds(
                                            S.vmuls(sq, T.float32(INV_D), m32),
                                            norm_eps_s,
                                            m32,
                                        )
                                        rstd = S.vdupv(
                                            S.vdiv(
                                                one,
                                                S.vsqrt(var, m32),
                                                m32,
                                                precision="ftz_true",
                                            ),
                                            m32,
                                        )
                                        z0 = S.vcvt(
                                            S.vld(z_pp[pp_e, t, base_v], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                        z1 = S.vcvt(
                                            S.vld(
                                                z_pp[pp_e, t, base_v + VL], "UNPK_B16"
                                            ),
                                            "float32",
                                            m32,
                                        )
                                        den0 = S.vadd(
                                            one, S.vexp(S.vneg(z0, m32), m32), m32
                                        )
                                        den1 = S.vadd(
                                            one, S.vexp(S.vneg(z1, m32), m32), m32
                                        )
                                        if gate_act == "sigmoid":
                                            g0 = S.vdiv(
                                                one, den0, m32, precision="ftz_true"
                                            )
                                            g1 = S.vdiv(
                                                one, den1, m32, precision="ftz_true"
                                            )
                                        else:
                                            g0 = S.vdiv(
                                                z0, den0, m32, precision="ftz_true"
                                            )
                                            g1 = S.vdiv(
                                                z1, den1, m32, precision="ftz_true"
                                            )
                                        y0 = S.vmul(
                                            S.vmul(S.vmul(o0, rstd, m32), nw0, m32),
                                            g0,
                                            m32,
                                        )
                                        y1 = S.vmul(
                                            S.vmul(S.vmul(o1, rstd, m32), nw1, m32),
                                            g1,
                                            m32,
                                        )
                                        S.vsts(
                                            y_ub[t, base_v],
                                            S.vcvt(y0, "bfloat16", m32),
                                            m32,
                                            "PK_B32",
                                        )
                                        S.vsts(
                                            y_ub[t, base_v + VL],
                                            S.vcvt(y1, "bfloat16", m32),
                                            m32,
                                            "PK_B32",
                                        )
                            T.copy(
                                y_ub,
                                Out[
                                    tok0_e : tok0_e + k_ver, hv0_e * d : hv0_e * d + GD
                                ],
                                l2_cache_ctrl=L2_STORE,
                            )
                            T.copy(
                                rv_ub,
                                RecV[b_e, 0:k_ver, hv0_e * d : hv0_e * d + GD],
                                l2_cache_ctrl=L2_STORE,
                            )
                        else:
                            with T.SimdVF():
                                m32 = S.pset(32, "PAT_ALL")
                                zb = S.vcvt(
                                    S.vdup(T.float32(0.0), "float32", m32),
                                    "bfloat16",
                                    m32,
                                )
                                for t in range(k_ver):
                                    for gi in range(G):
                                        S.vsts(y_ub[t, gi * d], zb, m32, "PK_B32")
                                        S.vsts(y_ub[t, gi * d + VL], zb, m32, "PK_B32")
                            T.copy(
                                y_ub,
                                Out[
                                    tok0_e : tok0_e + k_ver, hv0_e * d : hv0_e * d + GD
                                ],
                                l2_cache_ctrl=L2_STORE,
                            )

                # ================= STEP 2B (AIV): Pre-GEMM Conv1d + Gating + WY (step) =================
                if step < iters:
                    pp_p = step & 1
                    gid_p = bx * 2 + step * NUM_AIV + sid
                    if gid_p < total_groups:
                        b_p = T.truncdiv(gid_p, nk)
                        hk_p = gid_p % nk
                        hv0_p = hk_p * G
                        tok0_p = b_p * k_ver
                        slot_p = CacheIdx[b_p]
                        vld_p = T.if_then_else(
                            has_qsl != 0,
                            T.if_then_else(
                                slot_p >= 0,
                                T.if_then_else(QSL[b_p + 1] > QSL[b_p], 1, 0),
                                0,
                            ),
                            T.if_then_else(slot_p >= 0, 1, 0),
                        )
                        if vld_p == 1:
                            q_off = hk_p * d
                            k_off = Q_DIM + hk_p * d
                            v_off0 = Q_DIM + K_DIM + hv0_p * d
                            z_off0 = QKV_DIM + hv0_p * d

                            T.copy(
                                ConvState[
                                    slot_p, win_len - 3 : win_len, q_off : q_off + d
                                ],
                                q_win_ub[0:3, 0:d],
                            )
                            T.copy(
                                QKVZ[tok0_p : tok0_p + k_ver, q_off : q_off + d],
                                q_win_ub[3 : 3 + k_ver, 0:d],
                            )
                            T.copy(
                                ConvState[
                                    slot_p, win_len - 3 : win_len, k_off : k_off + d
                                ],
                                k_win_ub[0:3, 0:d],
                            )
                            T.copy(
                                QKVZ[tok0_p : tok0_p + k_ver, k_off : k_off + d],
                                k_win_ub[3 : 3 + k_ver, 0:d],
                            )
                            T.copy(
                                ConvState[
                                    slot_p, win_len - 3 : win_len, v_off0 : v_off0 + GD
                                ],
                                v_win_ub[0:3, 0:GD],
                            )
                            T.copy(
                                QKVZ[tok0_p : tok0_p + k_ver, v_off0 : v_off0 + GD],
                                v_win_ub[3 : 3 + k_ver, 0:GD],
                            )
                            T.copy(
                                QKVZ[tok0_p : tok0_p + k_ver, z_off0 : z_off0 + GD],
                                z_pp[pp_p, 0:k_ver, 0:GD],
                            )
                            T.copy(ConvW[0:4, q_off : q_off + d], cwq_ub)
                            T.copy(ConvW[0:4, k_off : k_off + d], cwk_ub)
                            T.copy(ConvW[0:4, v_off0 : v_off0 + GD], cwv_ub)
                            T.copy(
                                BA[tok0_p : tok0_p + k_ver, hv0_p : hv0_p + G],
                                b_ub[0:k_ver, 0:G],
                            )
                            T.copy(
                                BA[
                                    tok0_p : tok0_p + k_ver, nv + hv0_p : nv + hv0_p + G
                                ],
                                a_ub[0:k_ver, 0:G],
                            )
                            T.copy(ALog[hv0_p : hv0_p + G], alog_ub[0:G])
                            T.copy(DtBias[hv0_p : hv0_p + G], dtb_ub[0:G])

                            # 3 contiguous ConvState shift stores (overlapped with VEC, L2 NORMAL_FV)
                            T.copy(
                                q_win_ub[1 : 1 + win_len, 0:d],
                                ConvState[slot_p, 0:win_len, q_off : q_off + d],
                                l2_cache_ctrl=L2_STORE,
                            )
                            T.copy(
                                k_win_ub[1 : 1 + win_len, 0:d],
                                ConvState[slot_p, 0:win_len, k_off : k_off + d],
                                l2_cache_ctrl=L2_STORE,
                            )
                            T.copy(
                                v_win_ub[1 : 1 + win_len, 0:GD],
                                ConvState[slot_p, 0:win_len, v_off0 : v_off0 + GD],
                                l2_cache_ctrl=L2_STORE,
                            )

                            with T.SimdVF():
                                m32 = S.pset(32, "PAT_ALL")
                                m1 = S.pset(32, "PAT_VL1")
                                m_g = S.update_mask(G, 32)
                                one = S.vdup(T.float32(1.0), "float32", m32)
                                one_g = S.vdup(T.float32(1.0), "float32", m_g)
                                twenty = S.vdup(T.float32(20.0), "float32", m_g)

                                al_v = (
                                    S.vcvt(
                                        S.vld(alog_ub[0], "UNPK_B16"), "float32", m_g
                                    )
                                    if alog_dtype == "bfloat16"
                                    else S.vld(alog_ub[0], "NORM")
                                )
                                neg_exp_al = S.vneg(S.vexp(al_v, m_g), m_g)
                                db_v = (
                                    S.vcvt(S.vld(dtb_ub[0], "UNPK_B16"), "float32", m_g)
                                    if dt_bias_dtype == "bfloat16"
                                    else S.vld(dtb_ub[0], "NORM")
                                )

                                gc_acc = S.alloc_local((1,), "float32")
                                gc_acc[0] = S.vdup(T.float32(0.0), "float32", m_g)
                                for t in range(k_ver):
                                    bv = S.vcvt(
                                        S.vld(b_ub[t, 0], "UNPK_B16"), "float32", m_g
                                    )
                                    av = S.vcvt(
                                        S.vld(a_ub[t, 0], "UNPK_B16"), "float32", m_g
                                    )
                                    sp_in = S.vadd(av, db_v, m_g)
                                    sp = S.vsel(
                                        sp_in,
                                        S.vln(
                                            S.vadd(one_g, S.vexp(sp_in, m_g), m_g), m_g
                                        ),
                                        S.vcmp(sp_in, twenty, m_g, op="gt"),
                                    )
                                    gc_acc[0] = S.vadd(
                                        gc_acc[0], S.vmul(neg_exp_al, sp, m_g), m_g
                                    )
                                    beta_t = S.vdiv(
                                        one_g,
                                        S.vadd(
                                            one_g, S.vexp(S.vneg(bv, m_g), m_g), m_g
                                        ),
                                        m_g,
                                        precision="ftz_true",
                                    )
                                    S.vsts(gc_ub[t, 0], gc_acc[0], m_g, "NORM_B32")
                                    S.vsts(beta_ub[t, 0], beta_t, m_g, "NORM_B32")

                                s0 = S.alloc_local((2,), "float32")
                                s1 = S.alloc_local((2,), "float32")
                                s2 = S.alloc_local((2,), "float32")
                                acc = S.alloc_local((2,), "float32")
                                w0 = S.alloc_local((2,), "float32")
                                w1 = S.alloc_local((2,), "float32")
                                w2 = S.alloc_local((2,), "float32")
                                w3 = S.alloc_local((2,), "float32")

                                # Q Conv1d + SiLU + L2Norm (packed directly into wq_ub[Q_ROW0 + t])
                                for hi in T.unroll(2):
                                    oi = hi * VL
                                    s0[hi] = S.vcvt(
                                        S.vld(q_win_ub[0, oi], "UNPK_B16"),
                                        "float32",
                                        m32,
                                    )
                                    s1[hi] = S.vcvt(
                                        S.vld(q_win_ub[1, oi], "UNPK_B16"),
                                        "float32",
                                        m32,
                                    )
                                    s2[hi] = S.vcvt(
                                        S.vld(q_win_ub[2, oi], "UNPK_B16"),
                                        "float32",
                                        m32,
                                    )
                                    w0[hi] = S.vcvt(
                                        S.vld(cwq_ub[0, oi], "UNPK_B16"), "float32", m32
                                    )
                                    w1[hi] = S.vcvt(
                                        S.vld(cwq_ub[1, oi], "UNPK_B16"), "float32", m32
                                    )
                                    w2[hi] = S.vcvt(
                                        S.vld(cwq_ub[2, oi], "UNPK_B16"), "float32", m32
                                    )
                                    w3[hi] = S.vcvt(
                                        S.vld(cwq_ub[3, oi], "UNPK_B16"), "float32", m32
                                    )
                                for t in range(k_ver):
                                    x0 = S.vcvt(
                                        S.vld(q_win_ub[3 + t, 0], "UNPK_B16"),
                                        "float32",
                                        m32,
                                    )
                                    x1 = S.vcvt(
                                        S.vld(q_win_ub[3 + t, VL], "UNPK_B16"),
                                        "float32",
                                        m32,
                                    )
                                    acc[0] = S.vmul(s0[0], w0[0], m32)
                                    acc[1] = S.vmul(s0[1], w0[1], m32)
                                    S.vmula(acc[0], s1[0], w1[0], m32)
                                    S.vmula(acc[1], s1[1], w1[1], m32)
                                    S.vmula(acc[0], s2[0], w2[0], m32)
                                    S.vmula(acc[1], s2[1], w2[1], m32)
                                    S.vmula(acc[0], x0, w3[0], m32)
                                    S.vmula(acc[1], x1, w3[1], m32)
                                    s0[0], s1[0], s2[0] = s1[0], s2[0], x0
                                    s0[1], s1[1], s2[1] = s1[1], s2[1], x1
                                    q0 = S.vdiv(
                                        acc[0],
                                        S.vadd(
                                            one, S.vexp(S.vneg(acc[0], m32), m32), m32
                                        ),
                                        m32,
                                        precision="ftz_true",
                                    )
                                    q1 = S.vdiv(
                                        acc[1],
                                        S.vadd(
                                            one, S.vexp(S.vneg(acc[1], m32), m32), m32
                                        ),
                                        m32,
                                        precision="ftz_true",
                                    )
                                    sq = S.vcadd(
                                        S.vadd(
                                            S.vmul(q0, q0, m32),
                                            S.vmul(q1, q1, m32),
                                            m32,
                                        ),
                                        m32,
                                    )
                                    inv_q = S.vdupv(
                                        S.vdiv(
                                            one,
                                            S.vsqrt(S.vadds(sq, l2_eps_s, m32), m32),
                                            m32,
                                            precision="ftz_true",
                                        ),
                                        m32,
                                    )
                                    qn0 = S.vmul(q0, inv_q, m32)
                                    qn1 = S.vmul(q1, inv_q, m32)
                                    S.vsts(q_ub[t, 0], qn0, m32, "NORM_B32")
                                    S.vsts(q_ub[t, VL], qn1, m32, "NORM_B32")
                                    S.vsts(
                                        wq_ub[Q_ROW0 + t, 0],
                                        S.vcvt(qn0, "bfloat16", m32),
                                        m32,
                                        "PK_B32",
                                    )
                                    S.vsts(
                                        wq_ub[Q_ROW0 + t, VL],
                                        S.vcvt(qn1, "bfloat16", m32),
                                        m32,
                                        "PK_B32",
                                    )

                                # K Conv1d + SiLU + L2Norm
                                for hi in T.unroll(2):
                                    oi = hi * VL
                                    s0[hi] = S.vcvt(
                                        S.vld(k_win_ub[0, oi], "UNPK_B16"),
                                        "float32",
                                        m32,
                                    )
                                    s1[hi] = S.vcvt(
                                        S.vld(k_win_ub[1, oi], "UNPK_B16"),
                                        "float32",
                                        m32,
                                    )
                                    s2[hi] = S.vcvt(
                                        S.vld(k_win_ub[2, oi], "UNPK_B16"),
                                        "float32",
                                        m32,
                                    )
                                    w0[hi] = S.vcvt(
                                        S.vld(cwk_ub[0, oi], "UNPK_B16"), "float32", m32
                                    )
                                    w1[hi] = S.vcvt(
                                        S.vld(cwk_ub[1, oi], "UNPK_B16"), "float32", m32
                                    )
                                    w2[hi] = S.vcvt(
                                        S.vld(cwk_ub[2, oi], "UNPK_B16"), "float32", m32
                                    )
                                    w3[hi] = S.vcvt(
                                        S.vld(cwk_ub[3, oi], "UNPK_B16"), "float32", m32
                                    )
                                for t in range(k_ver):
                                    x0 = S.vcvt(
                                        S.vld(k_win_ub[3 + t, 0], "UNPK_B16"),
                                        "float32",
                                        m32,
                                    )
                                    x1 = S.vcvt(
                                        S.vld(k_win_ub[3 + t, VL], "UNPK_B16"),
                                        "float32",
                                        m32,
                                    )
                                    acc[0] = S.vmul(s0[0], w0[0], m32)
                                    acc[1] = S.vmul(s0[1], w0[1], m32)
                                    S.vmula(acc[0], s1[0], w1[0], m32)
                                    S.vmula(acc[1], s1[1], w1[1], m32)
                                    S.vmula(acc[0], s2[0], w2[0], m32)
                                    S.vmula(acc[1], s2[1], w2[1], m32)
                                    S.vmula(acc[0], x0, w3[0], m32)
                                    S.vmula(acc[1], x1, w3[1], m32)
                                    s0[0], s1[0], s2[0] = s1[0], s2[0], x0
                                    s0[1], s1[1], s2[1] = s1[1], s2[1], x1
                                    k0 = S.vdiv(
                                        acc[0],
                                        S.vadd(
                                            one, S.vexp(S.vneg(acc[0], m32), m32), m32
                                        ),
                                        m32,
                                        precision="ftz_true",
                                    )
                                    k1 = S.vdiv(
                                        acc[1],
                                        S.vadd(
                                            one, S.vexp(S.vneg(acc[1], m32), m32), m32
                                        ),
                                        m32,
                                        precision="ftz_true",
                                    )
                                    sq = S.vcadd(
                                        S.vadd(
                                            S.vmul(k0, k0, m32),
                                            S.vmul(k1, k1, m32),
                                            m32,
                                        ),
                                        m32,
                                    )
                                    inv_k = S.vdupv(
                                        S.vdiv(
                                            one,
                                            S.vsqrt(S.vadds(sq, l2_eps_s, m32), m32),
                                            m32,
                                            precision="ftz_true",
                                        ),
                                        m32,
                                    )
                                    kn0 = S.vmul(k0, inv_k, m32)
                                    kn1 = S.vmul(k1, inv_k, m32)
                                    S.vsts(k_ub[t, 0], kn0, m32, "NORM_B32")
                                    S.vsts(k_ub[t, VL], kn1, m32, "NORM_B32")
                                    S.vsts(
                                        rk_ub[t, 0],
                                        S.vcvt(kn0, "bfloat16", m32),
                                        m32,
                                        "PK_B32",
                                    )
                                    S.vsts(
                                        rk_ub[t, VL],
                                        S.vcvt(kn1, "bfloat16", m32),
                                        m32,
                                        "PK_B32",
                                    )

                                # V Conv1d + SiLU for all G heads
                                for gi in range(G):
                                    base_v = gi * d
                                    for hi in T.unroll(2):
                                        oi = base_v + hi * VL
                                        s0[hi] = S.vcvt(
                                            S.vld(v_win_ub[0, oi], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                        s1[hi] = S.vcvt(
                                            S.vld(v_win_ub[1, oi], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                        s2[hi] = S.vcvt(
                                            S.vld(v_win_ub[2, oi], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                        w0[hi] = S.vcvt(
                                            S.vld(cwv_ub[0, oi], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                        w1[hi] = S.vcvt(
                                            S.vld(cwv_ub[1, oi], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                        w2[hi] = S.vcvt(
                                            S.vld(cwv_ub[2, oi], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                        w3[hi] = S.vcvt(
                                            S.vld(cwv_ub[3, oi], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                    for t in range(k_ver):
                                        x0 = S.vcvt(
                                            S.vld(v_win_ub[3 + t, base_v], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                        x1 = S.vcvt(
                                            S.vld(
                                                v_win_ub[3 + t, base_v + VL], "UNPK_B16"
                                            ),
                                            "float32",
                                            m32,
                                        )
                                        acc[0] = S.vmul(s0[0], w0[0], m32)
                                        acc[1] = S.vmul(s0[1], w0[1], m32)
                                        S.vmula(acc[0], s1[0], w1[0], m32)
                                        S.vmula(acc[1], s1[1], w1[1], m32)
                                        S.vmula(acc[0], s2[0], w2[0], m32)
                                        S.vmula(acc[1], s2[1], w2[1], m32)
                                        S.vmula(acc[0], x0, w3[0], m32)
                                        S.vmula(acc[1], x1, w3[1], m32)
                                        s0[0], s1[0], s2[0] = s1[0], s2[0], x0
                                        s0[1], s1[1], s2[1] = s1[1], s2[1], x1
                                        v0 = S.vdiv(
                                            acc[0],
                                            S.vadd(
                                                one,
                                                S.vexp(S.vneg(acc[0], m32), m32),
                                                m32,
                                            ),
                                            m32,
                                            precision="ftz_true",
                                        )
                                        v1 = S.vdiv(
                                            acc[1],
                                            S.vadd(
                                                one,
                                                S.vexp(S.vneg(acc[1], m32), m32),
                                                m32,
                                            ),
                                            m32,
                                            precision="ftz_true",
                                        )
                                        S.vsts(v_ub[t, base_v], v0, m32, "NORM_B32")
                                        S.vsts(
                                            v_ub[t, base_v + VL], v1, m32, "NORM_B32"
                                        )

                                # Gram + single batched 64-lane S.vexp for all G heads
                                S.mem_bar("VST_VLD")
                                dot_tmp = S.alloc_local((1,), "float32")
                                for i_t in T.unroll(k_ver):
                                    qi0 = S.vld(q_ub[i_t, 0], "NORM")
                                    qi1 = S.vld(q_ub[i_t, VL], "NORM")
                                    ki0 = S.vld(k_ub[i_t, 0], "NORM")
                                    ki1 = S.vld(k_ub[i_t, VL], "NORM")
                                    for j_t in T.unroll(i_t + 1):
                                        kj0 = S.vld(k_ub[j_t, 0], "NORM")
                                        kj1 = S.vld(k_ub[j_t, VL], "NORM")
                                        dot_tmp[0] = S.vmul(qi0, kj0, m32)
                                        S.vmula(dot_tmp[0], qi1, kj1, m32)
                                        S.vsts(
                                            qkt_ub[i_t, j_t],
                                            S.vcadd(dot_tmp[0], m32),
                                            m1,
                                            "ONEPT_B32",
                                        )
                                        if j_t < i_t:
                                            dot_tmp[0] = S.vmul(ki0, kj0, m32)
                                            S.vmula(dot_tmp[0], ki1, kj1, m32)
                                            S.vsts(
                                                kkt_ub[i_t, j_t],
                                                S.vcadd(dot_tmp[0], m32),
                                                m1,
                                                "ONEPT_B32",
                                            )
                                for gi in tuple(range(G)):
                                    base_e = gi * PER_HEAD_EXP
                                    for i_t in tuple(range(k_ver)):
                                        S.vsts(
                                            exp_in_ub[base_e + i_t],
                                            S.vld(gc_ub[i_t, gi], "BRC_B32"),
                                            m1,
                                            "ONEPT_B32",
                                        )
                                    for i_t in tuple(range(1, k_ver)):
                                        gi_v = S.vld(gc_ub[i_t, gi], "BRC_B32")
                                        row_i = (i_t * (i_t - 1)) // 2
                                        for j_t in tuple(range(i_t)):
                                            gj_v = S.vld(gc_ub[j_t, gi], "BRC_B32")
                                            S.vsts(
                                                exp_in_ub[base_e + k_ver + row_i + j_t],
                                                S.vsub(gi_v, gj_v, m1),
                                                m1,
                                                "ONEPT_B32",
                                            )
                                S.mem_bar("VST_VLD")
                                S.vsts(
                                    exp_out_ub[0],
                                    S.vexp(S.vld(exp_in_ub[0], "NORM"), m32),
                                    m32,
                                    "NORM_B32",
                                )

                            # Store RecK & RecG with NORMAL_FV (avoids L2 CI storms on narrow RecG stores)
                            T.copy(
                                rk_ub[0:k_ver, 0:d],
                                RecK[b_p, 0:k_ver, hk_p, 0:d],
                                l2_cache_ctrl=L2_STORE,
                            )
                            T.copy(
                                gc_ub[0:k_ver, 0:G],
                                RecG[b_p, 0:k_ver, hv0_p : hv0_p + G],
                                l2_cache_ctrl=L2_STORE,
                            )

                            # Exact SSA-register WY inverse T = (I + L)^{-1} (0 mem_bar, 0 stack spill)
                            with T.SimdVF():
                                m32 = S.pset(32, "PAT_ALL")
                                m1 = S.pset(32, "PAT_VL1")
                                w_acc = S.alloc_local((2,), "float32")
                                u_acc = S.alloc_local((2,), "float32")

                                for gi in tuple(range(G)):
                                    base_e = gi * PER_HEAD_EXP
                                    b_regs = {}
                                    be_regs = {}
                                    for i_t in tuple(range(k_ver)):
                                        eg_i = S.vld(
                                            exp_out_ub[base_e + i_t], "BRC_B32"
                                        )
                                        b_i = S.vld(beta_ub[i_t, gi], "BRC_B32")
                                        b_regs[i_t] = b_i
                                        be_regs[i_t] = S.vmul(b_i, eg_i, m32)
                                        S.vsts(
                                            eg_pp[pp_p, gi, i_t], eg_i, m1, "ONEPT_B32"
                                        )
                                        S.vsts(
                                            A_pp[pp_p, gi, i_t, i_t],
                                            S.vld(qkt_ub[i_t, i_t], "BRC_B32"),
                                            m1,
                                            "ONEPT_B32",
                                        )
                                    L_regs = {}
                                    for i_t in tuple(range(1, k_ver)):
                                        row_i = (i_t * (i_t - 1)) // 2
                                        for j_t in tuple(range(i_t)):
                                            eg_ij = S.vld(
                                                exp_out_ub[
                                                    base_e + k_ver + row_i + j_t
                                                ],
                                                "BRC_B32",
                                            )
                                            qkt_ij = S.vld(qkt_ub[i_t, j_t], "BRC_B32")
                                            kkt_ij = S.vld(kkt_ub[i_t, j_t], "BRC_B32")
                                            S.vsts(
                                                A_pp[pp_p, gi, i_t, j_t],
                                                S.vmul(qkt_ij, eg_ij, m1),
                                                m1,
                                                "ONEPT_B32",
                                            )
                                            L_regs[(i_t, j_t)] = S.vmul(
                                                S.vmul(kkt_ij, b_regs[i_t], m32),
                                                eg_ij,
                                                m32,
                                            )
                                    T_regs = {}
                                    for i_t in tuple(range(1, k_ver)):
                                        for j_t in tuple(range(i_t)):
                                            val = S.vneg(L_regs[(i_t, j_t)], m32)
                                            for m_t in tuple(range(j_t + 1, i_t)):
                                                val = S.vsub(
                                                    val,
                                                    S.vmul(
                                                        L_regs[(i_t, m_t)],
                                                        T_regs[(m_t, j_t)],
                                                        m32,
                                                    ),
                                                    m32,
                                                )
                                            T_regs[(i_t, j_t)] = val
                                    base_v = gi * d
                                    for i_t in tuple(range(k_ver)):
                                        w_acc[0] = S.vmul(
                                            S.vld(k_ub[i_t, 0], "NORM"),
                                            be_regs[i_t],
                                            m32,
                                        )
                                        w_acc[1] = S.vmul(
                                            S.vld(k_ub[i_t, VL], "NORM"),
                                            be_regs[i_t],
                                            m32,
                                        )
                                        u_acc[0] = S.vmul(
                                            S.vld(v_ub[i_t, base_v], "NORM"),
                                            b_regs[i_t],
                                            m32,
                                        )
                                        u_acc[1] = S.vmul(
                                            S.vld(v_ub[i_t, base_v + VL], "NORM"),
                                            b_regs[i_t],
                                            m32,
                                        )
                                        for j_t in tuple(range(i_t)):
                                            tij = T_regs[(i_t, j_t)]
                                            tw = S.vmul(tij, be_regs[j_t], m32)
                                            tu = S.vmul(tij, b_regs[j_t], m32)
                                            S.vmula(
                                                w_acc[0],
                                                S.vld(k_ub[j_t, 0], "NORM"),
                                                tw,
                                                m32,
                                            )
                                            S.vmula(
                                                w_acc[1],
                                                S.vld(k_ub[j_t, VL], "NORM"),
                                                tw,
                                                m32,
                                            )
                                            S.vmula(
                                                u_acc[0],
                                                S.vld(v_ub[j_t, base_v], "NORM"),
                                                tu,
                                                m32,
                                            )
                                            S.vmula(
                                                u_acc[1],
                                                S.vld(v_ub[j_t, base_v + VL], "NORM"),
                                                tu,
                                                m32,
                                            )
                                        S.vsts(
                                            wq_ub[gi * k_ver + i_t, 0],
                                            S.vcvt(w_acc[0], "bfloat16", m32),
                                            m32,
                                            "PK_B32",
                                        )
                                        S.vsts(
                                            wq_ub[gi * k_ver + i_t, VL],
                                            S.vcvt(w_acc[1], "bfloat16", m32),
                                            m32,
                                            "PK_B32",
                                        )
                                        S.vsts(
                                            u_pp[pp_p, gi, i_t, 0],
                                            u_acc[0],
                                            m32,
                                            "NORM_B32",
                                        )
                                        S.vsts(
                                            u_pp[pp_p, gi, i_t, VL],
                                            u_acc[1],
                                            m32,
                                            "NORM_B32",
                                        )

                # ================= STEP 3 (CROSS-CORE HANDOFF, DEADLOCK-FREE) =================
                if step < iters:
                    if (step & 1) == 0:
                        T.dual_copy(wq_ub, wq_l1_0)
                    else:
                        T.dual_copy(wq_ub, wq_l1_1)

                if step >= 1 and step <= iters:
                    for g in tuple(range(G)):
                        if sid == 0:
                            T.copy(out0_l0cs[g], whqh_all_ub[g, 0:BR, 0:d])
                        else:
                            T.copy(out1_l0cs[g], whqh_all_ub[g, 0:BR, 0:d])

    return tilelang.compile(main, target="ascend")


@lru_cache(maxsize=64)
def _compile_gdn_verify_general_kernel(
    nk: int,
    nv: int,
    d: int,
    k_ver: int,
    win_len: int,
    num_aic: int,
    alog_dtype: str,
    dt_bias_dtype: str,
    norm_w_dtype: str,
    gate_act: str,
    ssm_dtype: str = "bfloat16",
    apply_norm: bool = True,
    in_cols: int = 0,
    has_conv_bias: bool = False,
    conv_bias_dtype: str = "bfloat16",
):
    """Generalized 3-stage cross-core pipelined TileLang GDN Verify kernel.

    Covers k_ver in [1, 16], G in [1, 8], BF16/FP32 SSM states, optional conv_bias,
    and optional gated RMSNorm (norm_weight=None) with O(1)-in-G UB footprint.
    """
    G = nv // nk
    VL = 64
    NUM_AIV = num_aic * 2
    BR = ((2 * k_ver) + 15) // 16 * 16
    Q_ROW0 = k_ver
    Q_DIM = nk * d
    K_DIM = nk * d
    V_DIM = nv * d
    QKV_DIM = Q_DIM + K_DIM + V_DIM
    QKVZ_DIM = in_cols if in_cols > 0 else (QKV_DIM + V_DIM)
    INV_D = 1.0 / float(d)
    IS_FP32_SSM = ssm_dtype == "float32"
    L2_LOAD = "NOTALLOC_KEEP"
    L2_STORE = "NORMAL_FV"

    @T.macro
    def _add_bias_128(acc, cb_ub, m32):
        if has_conv_bias:
            if conv_bias_dtype == "bfloat16":
                b0 = S.vcvt(S.vld(cb_ub[0], "UNPK_B16"), "float32", m32)
                b1 = S.vcvt(S.vld(cb_ub[VL], "UNPK_B16"), "float32", m32)
            else:
                b0 = S.vld(cb_ub[0], "NORM")
                b1 = S.vld(cb_ub[VL], "NORM")
            acc[0] = S.vadd(acc[0], b0, m32)
            acc[1] = S.vadd(acc[1], b1, m32)

    @T.prim_func
    def main(
        QKVZ: T.Tensor((T.dynamic("BT"), QKVZ_DIM), "bfloat16"),
        BA: T.Tensor((T.dynamic("BT"), 2 * nv), "bfloat16"),
        ConvW: T.Tensor((4, QKV_DIM), "bfloat16"),
        ConvBias: T.Tensor((QKV_DIM,), conv_bias_dtype),
        ConvState: T.Tensor((T.dynamic("NS"), win_len, QKV_DIM), "bfloat16"),
        SSMState: T.Tensor((T.dynamic("NS"), nv, d, d), ssm_dtype),
        CacheIdx: T.Tensor((T.dynamic("B"),), "int32"),
        QSL: T.Tensor((T.dynamic("BP1"),), "int32"),
        ALog: T.Tensor((nv,), alog_dtype),
        DtBias: T.Tensor((nv,), dt_bias_dtype),
        NormW: T.Tensor((d,), norm_w_dtype),
        Out: T.Tensor((T.dynamic("BT_O"), V_DIM), "bfloat16"),
        RecK: T.Tensor((T.dynamic("MBS"), k_ver, nk, d), "bfloat16"),
        RecV: T.Tensor((T.dynamic("MBS"), k_ver, V_DIM), "bfloat16"),
        RecG: T.Tensor((T.dynamic("MBS"), k_ver, nv), "float32"),
        B_s: T.int32,
        has_qsl: T.int32,
        scale_s: T.float32,
        l2_eps_s: T.float32,
        norm_eps_s: T.float32,
    ):
        with T.MixedKernel(num_aic, sids=2) as (bx, sid):
            # Cube L1 / L0A / L0B / L0C buffers (single V-head per step => tiny O(1)-in-G footprint)
            wq_l1_0 = T.alloc_l1((2 * BR, d), "bfloat16")
            wq_l1_1 = T.alloc_l1((2 * BR, d), "bfloat16")
            if IS_FP32_SSM:
                h_l1_0 = T.alloc_l1((2 * d, d), "bfloat16")
                h_l1_1 = T.alloc_l1((2 * d, d), "bfloat16")
            else:
                h0_l1_0 = T.alloc_l1((d, d), "bfloat16")
                h0_l1_1 = T.alloc_l1((d, d), "bfloat16")
            wq_l0a_0 = T.alloc_l0a((BR, d), "bfloat16")
            wq_l0a_1 = T.alloc_l0a((BR, d), "bfloat16")
            h0_l0b = T.alloc_l0b((d, d), "bfloat16")
            out0_l0c = T.alloc_l0c((BR, d), "float32")
            out1_l0c = T.alloc_l0c((BR, d), "float32")

            # Per-AIV UB buffers (O(1) in G; works for k_ver in [1, 16], G in [1, 8])
            nw_ub = T.alloc_shared((d,), norm_w_dtype)
            if apply_norm:
                T.copy(NormW[0:d], nw_ub)

            q_win_ub = T.alloc_shared((3 + k_ver, d), "bfloat16")
            k_win_ub = T.alloc_shared((3 + k_ver, d), "bfloat16")
            v_win_ub = T.alloc_shared((3 + k_ver, d), "bfloat16")
            cwq_ub = T.alloc_shared((4, d), "bfloat16")
            cwk_ub = T.alloc_shared((4, d), "bfloat16")
            cwv_ub = T.alloc_shared((4, d), "bfloat16")
            if has_conv_bias:
                cbq_ub = T.alloc_shared((d,), conv_bias_dtype)
                cbk_ub = T.alloc_shared((d,), conv_bias_dtype)
                cbv_ub = T.alloc_shared((d,), conv_bias_dtype)

            b_ub = T.alloc_shared((k_ver, VL), "bfloat16")
            a_ub = T.alloc_shared((k_ver, VL), "bfloat16")
            alog_ub = T.alloc_shared((VL,), alog_dtype)
            dtb_ub = T.alloc_shared((VL,), dt_bias_dtype)

            q_ub = T.alloc_shared((k_ver, d), "float32")
            k_ub = T.alloc_shared((k_ver, d), "float32")
            rk_ub = T.alloc_shared((k_ver, d), "bfloat16")
            ks_ub = T.alloc_shared((k_ver, d), "float32")
            vs_ub = T.alloc_shared((k_ver, d), "float32")
            gc_ub = T.alloc_shared((k_ver, VL), "float32")
            beta_ub = T.alloc_shared((k_ver, VL), "float32")
            gc_head_ub = T.alloc_shared((VL,), "float32")
            beta_head_ub = T.alloc_shared((VL,), "float32")
            be_head_ub = T.alloc_shared((VL,), "float32")

            # Stride-VL rows guarantee 256B alignment for S.vld(..., "NORM")
            kkt_ub = T.alloc_shared((k_ver, VL), "float32")
            qkt_ub = T.alloc_shared((k_ver, VL), "float32")
            L_ub = T.alloc_shared((k_ver, VL), "float32")
            T_ub = T.alloc_shared((k_ver, VL), "float32")

            # 2-slot ping-pong AIV buffers surviving from Phase1(step) -> Phase2b(step)
            z_pp = T.alloc_shared((2, k_ver, d), "bfloat16")
            u_pp = T.alloc_shared((2, k_ver, d), "float32")
            A_pp = T.alloc_shared((2, k_ver, VL), "float32")
            eg_pp = T.alloc_shared((2, VL), "float32")

            wq_ub = T.alloc_shared((BR, d), "bfloat16")
            whqh_ub = T.alloc_shared((BR, d), "float32")
            vn_ub = T.alloc_shared((k_ver, d), "float32")
            rv_ub = T.alloc_shared((k_ver, d), "bfloat16")
            y_ub = T.alloc_shared((k_ver, d), "bfloat16")

            if IS_FP32_SSM:
                h_bf16_ub = T.alloc_shared((d, d), "bfloat16")
                h_f32_tile = T.alloc_shared((32, d), "float32")

            with T.SimdVF():
                m32 = S.pset(32, "PAT_ALL")
                zb = S.vcvt(S.vdup(T.float32(0.0), "float32", m32), "bfloat16", m32)
                for rr in range(BR):
                    S.vsts(wq_ub[rr, 0], zb, m32, "PK_B32")
                    S.vsts(wq_ub[rr, VL], zb, m32, "PK_B32")

            total_groups = B_s * nk
            iters = T.if_then_else(
                bx * 2 < total_groups,
                T.truncdiv(total_groups - bx * 2 + NUM_AIV - 1, NUM_AIV),
                0,
            )
            total_v = iters * G
            n_steps = T.if_then_else(total_v > 0, total_v + 2, 0)

            for step in T.serial(n_steps):
                # ================= STEP 1 (AIC): Cube GEMM for v_c = step - 1 =================
                if step >= 1 and step <= total_v:
                    v_c = step - 1
                    it_c = v_c // G
                    gi_c = v_c % G
                    gid0_c = bx * 2 + it_c * NUM_AIV
                    gid1_c = gid0_c + 1

                    if (v_c & 1) == 0:
                        T.copy(wq_l1_0[0:BR, 0:d], wq_l0a_0)
                        T.copy(wq_l1_0[BR : 2 * BR, 0:d], wq_l0a_1)
                    else:
                        T.copy(wq_l1_1[0:BR, 0:d], wq_l0a_0)
                        T.copy(wq_l1_1[BR : 2 * BR, 0:d], wq_l0a_1)

                    if IS_FP32_SSM:
                        if (v_c & 1) == 0:
                            T.copy(h_l1_0[0:d, 0:d], h0_l0b)
                            T.gemm(
                                wq_l0a_0,
                                h0_l0b,
                                out0_l0c,
                                transpose_B=True,
                                clear_accum=True,
                            )
                            T.copy(h_l1_0[d : 2 * d, 0:d], h0_l0b)
                            T.gemm(
                                wq_l0a_1,
                                h0_l0b,
                                out1_l0c,
                                transpose_B=True,
                                clear_accum=True,
                            )
                        else:
                            T.copy(h_l1_1[0:d, 0:d], h0_l0b)
                            T.gemm(
                                wq_l0a_0,
                                h0_l0b,
                                out0_l0c,
                                transpose_B=True,
                                clear_accum=True,
                            )
                            T.copy(h_l1_1[d : 2 * d, 0:d], h0_l0b)
                            T.gemm(
                                wq_l0a_1,
                                h0_l0b,
                                out1_l0c,
                                transpose_B=True,
                                clear_accum=True,
                            )
                    else:
                        b0_c = T.min(T.truncdiv(gid0_c, nk), B_s - 1)
                        hk0_c = gid0_c % nk
                        sl0_raw = CacheIdx[b0_c]
                        sl0_c = T.if_then_else(
                            gid0_c < total_groups,
                            T.if_then_else(sl0_raw >= 0, sl0_raw, 0),
                            0,
                        )
                        b1_c = T.min(T.truncdiv(gid1_c, nk), B_s - 1)
                        hk1_c = gid1_c % nk
                        sl1_raw = CacheIdx[b1_c]
                        sl1_c = T.if_then_else(
                            gid1_c < total_groups,
                            T.if_then_else(sl1_raw >= 0, sl1_raw, 0),
                            0,
                        )
                        T.copy(
                            SSMState[sl0_c, hk0_c * G + gi_c, 0:d, 0:d],
                            h0_l1_0,
                            l2_cache_ctrl=L2_LOAD,
                        )
                        T.copy(h0_l1_0, h0_l0b)
                        T.gemm(
                            wq_l0a_0,
                            h0_l0b,
                            out0_l0c,
                            transpose_B=True,
                            clear_accum=True,
                        )
                        T.copy(
                            SSMState[sl1_c, hk1_c * G + gi_c, 0:d, 0:d],
                            h0_l1_1,
                            l2_cache_ctrl=L2_LOAD,
                        )
                        T.copy(h0_l1_1, h0_l0b)
                        T.gemm(
                            wq_l0a_1,
                            h0_l0b,
                            out1_l0c,
                            transpose_B=True,
                            clear_accum=True,
                        )

                # ================= STEP 2A (AIV): Post-GEMM + optional RMSNorm (step - 2) =================
                if step >= 2:
                    v_e = step - 2
                    it_e = v_e // G
                    gi_e = v_e % G
                    pp_e = v_e & 1
                    gid_e = bx * 2 + it_e * NUM_AIV + sid
                    if gid_e < total_groups:
                        b_e = T.truncdiv(gid_e, nk)
                        hk_e = gid_e % nk
                        hv_e = hk_e * G + gi_e
                        tok0_e = b_e * k_ver
                        sl_e = CacheIdx[b_e]
                        vld_e = T.if_then_else(
                            has_qsl != 0,
                            T.if_then_else(
                                sl_e >= 0,
                                T.if_then_else(QSL[b_e + 1] > QSL[b_e], 1, 0),
                                0,
                            ),
                            T.if_then_else(sl_e >= 0, 1, 0),
                        )
                        if vld_e == 1:
                            with T.SimdVF():
                                m32 = S.pset(32, "PAT_ALL")
                                one = S.vdup(T.float32(1.0), "float32", m32)
                                if apply_norm:
                                    if norm_w_dtype == "bfloat16":
                                        nw0 = S.vcvt(
                                            S.vld(nw_ub[0], "UNPK_B16"), "float32", m32
                                        )
                                        nw1 = S.vcvt(
                                            S.vld(nw_ub[VL], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                    else:
                                        nw0 = S.vld(nw_ub[0], "NORM")
                                        nw1 = S.vld(nw_ub[VL], "NORM")
                                o_acc = S.alloc_local((2,), "float32")
                                for t in range(k_ver):
                                    vn0 = S.vsub(
                                        S.vld(u_pp[pp_e, t, 0], "NORM"),
                                        S.vld(whqh_ub[t, 0], "NORM"),
                                        m32,
                                    )
                                    vn1 = S.vsub(
                                        S.vld(u_pp[pp_e, t, VL], "NORM"),
                                        S.vld(whqh_ub[t, VL], "NORM"),
                                        m32,
                                    )
                                    S.vsts(vn_ub[t, 0], vn0, m32, "NORM_B32")
                                    S.vsts(vn_ub[t, VL], vn1, m32, "NORM_B32")
                                    S.vsts(
                                        rv_ub[t, 0],
                                        S.vcvt(vn0, "bfloat16", m32),
                                        m32,
                                        "PK_B32",
                                    )
                                    S.vsts(
                                        rv_ub[t, VL],
                                        S.vcvt(vn1, "bfloat16", m32),
                                        m32,
                                        "PK_B32",
                                    )
                                S.mem_bar("VST_VLD")
                                for t in range(k_ver):
                                    eg_t = S.vld(eg_pp[pp_e, t], "BRC_B32")
                                    o_acc[0] = S.vmul(
                                        S.vld(whqh_ub[Q_ROW0 + t, 0], "NORM"),
                                        eg_t,
                                        m32,
                                    )
                                    o_acc[1] = S.vmul(
                                        S.vld(whqh_ub[Q_ROW0 + t, VL], "NORM"),
                                        eg_t,
                                        m32,
                                    )
                                    for j_t in range(t + 1):
                                        aij = S.vld(A_pp[pp_e, t, j_t], "BRC_B32")
                                        S.vmula(
                                            o_acc[0],
                                            S.vld(vn_ub[j_t, 0], "NORM"),
                                            aij,
                                            m32,
                                        )
                                        S.vmula(
                                            o_acc[1],
                                            S.vld(vn_ub[j_t, VL], "NORM"),
                                            aij,
                                            m32,
                                        )
                                    o0 = S.vmuls(o_acc[0], scale_s, m32)
                                    o1 = S.vmuls(o_acc[1], scale_s, m32)
                                    if apply_norm:
                                        sq = S.vcadd(
                                            S.vadd(
                                                S.vmul(o0, o0, m32),
                                                S.vmul(o1, o1, m32),
                                                m32,
                                            ),
                                            m32,
                                        )
                                        var = S.vadds(
                                            S.vmuls(sq, T.float32(INV_D), m32),
                                            norm_eps_s,
                                            m32,
                                        )
                                        rstd = S.vdupv(
                                            S.vdiv(
                                                one,
                                                S.vsqrt(var, m32),
                                                m32,
                                                precision="ftz_true",
                                            ),
                                            m32,
                                        )
                                        z0 = S.vcvt(
                                            S.vld(z_pp[pp_e, t, 0], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                        z1 = S.vcvt(
                                            S.vld(z_pp[pp_e, t, VL], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                        den0 = S.vadd(
                                            one, S.vexp(S.vneg(z0, m32), m32), m32
                                        )
                                        den1 = S.vadd(
                                            one, S.vexp(S.vneg(z1, m32), m32), m32
                                        )
                                        if gate_act == "sigmoid":
                                            g0 = S.vdiv(
                                                one, den0, m32, precision="ftz_true"
                                            )
                                            g1 = S.vdiv(
                                                one, den1, m32, precision="ftz_true"
                                            )
                                        else:
                                            g0 = S.vdiv(
                                                z0, den0, m32, precision="ftz_true"
                                            )
                                            g1 = S.vdiv(
                                                z1, den1, m32, precision="ftz_true"
                                            )
                                        y0 = S.vmul(
                                            S.vmul(S.vmul(o0, rstd, m32), nw0, m32),
                                            g0,
                                            m32,
                                        )
                                        y1 = S.vmul(
                                            S.vmul(S.vmul(o1, rstd, m32), nw1, m32),
                                            g1,
                                            m32,
                                        )
                                    else:
                                        y0 = o0
                                        y1 = o1
                                    S.vsts(
                                        y_ub[t, 0],
                                        S.vcvt(y0, "bfloat16", m32),
                                        m32,
                                        "PK_B32",
                                    )
                                    S.vsts(
                                        y_ub[t, VL],
                                        S.vcvt(y1, "bfloat16", m32),
                                        m32,
                                        "PK_B32",
                                    )
                            T.copy(
                                y_ub,
                                Out[
                                    tok0_e : tok0_e + k_ver, hv_e * d : (hv_e + 1) * d
                                ],
                                l2_cache_ctrl=L2_STORE,
                            )
                            T.copy(
                                rv_ub,
                                RecV[b_e, 0:k_ver, hv_e * d : (hv_e + 1) * d],
                                l2_cache_ctrl=L2_STORE,
                            )
                        else:
                            with T.SimdVF():
                                m32 = S.pset(32, "PAT_ALL")
                                zb = S.vcvt(
                                    S.vdup(T.float32(0.0), "float32", m32),
                                    "bfloat16",
                                    m32,
                                )
                                for t in range(k_ver):
                                    S.vsts(y_ub[t, 0], zb, m32, "PK_B32")
                                    S.vsts(y_ub[t, VL], zb, m32, "PK_B32")
                            T.copy(
                                y_ub,
                                Out[
                                    tok0_e : tok0_e + k_ver, hv_e * d : (hv_e + 1) * d
                                ],
                                l2_cache_ctrl=L2_STORE,
                            )

                # ================= STEP 2B (AIV): Pre-GEMM Conv1d + Gating + WY (step) =================
                if step < total_v:
                    it_p = step // G
                    gi_p = step % G
                    pp_p = step & 1
                    gid_p = bx * 2 + it_p * NUM_AIV + sid
                    if gid_p < total_groups:
                        b_p = T.truncdiv(gid_p, nk)
                        hk_p = gid_p % nk
                        hv0_p = hk_p * G
                        hv_p = hv0_p + gi_p
                        tok0_p = b_p * k_ver
                        slot_p = CacheIdx[b_p]
                        vld_p = T.if_then_else(
                            has_qsl != 0,
                            T.if_then_else(
                                slot_p >= 0,
                                T.if_then_else(QSL[b_p + 1] > QSL[b_p], 1, 0),
                                0,
                            ),
                            T.if_then_else(slot_p >= 0, 1, 0),
                        )
                        if vld_p == 1:
                            # --- Once per K-head group (gi_p == 0): Q/K Conv1d + Gating + Gram ---
                            if gi_p == 0:
                                q_off = hk_p * d
                                k_off = Q_DIM + hk_p * d
                                T.copy(
                                    ConvState[
                                        slot_p, win_len - 3 : win_len, q_off : q_off + d
                                    ],
                                    q_win_ub[0:3, 0:d],
                                )
                                T.copy(
                                    QKVZ[tok0_p : tok0_p + k_ver, q_off : q_off + d],
                                    q_win_ub[3 : 3 + k_ver, 0:d],
                                )
                                T.copy(
                                    ConvState[
                                        slot_p, win_len - 3 : win_len, k_off : k_off + d
                                    ],
                                    k_win_ub[0:3, 0:d],
                                )
                                T.copy(
                                    QKVZ[tok0_p : tok0_p + k_ver, k_off : k_off + d],
                                    k_win_ub[3 : 3 + k_ver, 0:d],
                                )
                                T.copy(ConvW[0:4, q_off : q_off + d], cwq_ub)
                                T.copy(ConvW[0:4, k_off : k_off + d], cwk_ub)
                                if has_conv_bias:
                                    T.copy(ConvBias[q_off : q_off + d], cbq_ub)
                                    T.copy(ConvBias[k_off : k_off + d], cbk_ub)
                                T.copy(
                                    BA[tok0_p : tok0_p + k_ver, hv0_p : hv0_p + G],
                                    b_ub[0:k_ver, 0:G],
                                )
                                T.copy(
                                    BA[
                                        tok0_p : tok0_p + k_ver,
                                        nv + hv0_p : nv + hv0_p + G,
                                    ],
                                    a_ub[0:k_ver, 0:G],
                                )
                                T.copy(ALog[hv0_p : hv0_p + G], alog_ub[0:G])
                                T.copy(DtBias[hv0_p : hv0_p + G], dtb_ub[0:G])

                                T.copy(
                                    q_win_ub[1 : 1 + win_len, 0:d],
                                    ConvState[slot_p, 0:win_len, q_off : q_off + d],
                                    l2_cache_ctrl=L2_STORE,
                                )
                                T.copy(
                                    k_win_ub[1 : 1 + win_len, 0:d],
                                    ConvState[slot_p, 0:win_len, k_off : k_off + d],
                                    l2_cache_ctrl=L2_STORE,
                                )

                                with T.SimdVF():
                                    m32 = S.pset(32, "PAT_ALL")
                                    m1 = S.pset(32, "PAT_VL1")
                                    m_g = S.update_mask(G, 32)
                                    one = S.vdup(T.float32(1.0), "float32", m32)
                                    one_g = S.vdup(T.float32(1.0), "float32", m_g)
                                    twenty = S.vdup(T.float32(20.0), "float32", m_g)

                                    al_v = (
                                        S.vcvt(
                                            S.vld(alog_ub[0], "UNPK_B16"),
                                            "float32",
                                            m_g,
                                        )
                                        if alog_dtype == "bfloat16"
                                        else S.vld(alog_ub[0], "NORM")
                                    )
                                    neg_exp_al = S.vneg(S.vexp(al_v, m_g), m_g)
                                    db_v = (
                                        S.vcvt(
                                            S.vld(dtb_ub[0], "UNPK_B16"),
                                            "float32",
                                            m_g,
                                        )
                                        if dt_bias_dtype == "bfloat16"
                                        else S.vld(dtb_ub[0], "NORM")
                                    )
                                    gc_acc = S.alloc_local((1,), "float32")
                                    gc_acc[0] = S.vdup(T.float32(0.0), "float32", m_g)
                                    for t in range(k_ver):
                                        bv = S.vcvt(
                                            S.vld(b_ub[t, 0], "UNPK_B16"),
                                            "float32",
                                            m_g,
                                        )
                                        av = S.vcvt(
                                            S.vld(a_ub[t, 0], "UNPK_B16"),
                                            "float32",
                                            m_g,
                                        )
                                        sp_in = S.vadd(av, db_v, m_g)
                                        sp = S.vsel(
                                            sp_in,
                                            S.vln(
                                                S.vadd(
                                                    one_g, S.vexp(sp_in, m_g), m_g
                                                ),
                                                m_g,
                                            ),
                                            S.vcmp(sp_in, twenty, m_g, op="gt"),
                                        )
                                        gc_acc[0] = S.vadd(
                                            gc_acc[0], S.vmul(neg_exp_al, sp, m_g), m_g
                                        )
                                        beta_t = S.vdiv(
                                            one_g,
                                            S.vadd(
                                                one_g,
                                                S.vexp(S.vneg(bv, m_g), m_g),
                                                m_g,
                                            ),
                                            m_g,
                                            precision="ftz_true",
                                        )
                                        S.vsts(gc_ub[t, 0], gc_acc[0], m_g, "NORM_B32")
                                        S.vsts(beta_ub[t, 0], beta_t, m_g, "NORM_B32")

                                    s0 = S.alloc_local((2,), "float32")
                                    s1 = S.alloc_local((2,), "float32")
                                    s2 = S.alloc_local((2,), "float32")
                                    acc = S.alloc_local((2,), "float32")
                                    w0 = S.alloc_local((2,), "float32")
                                    w1 = S.alloc_local((2,), "float32")
                                    w2 = S.alloc_local((2,), "float32")
                                    w3 = S.alloc_local((2,), "float32")

                                    # Q Conv1d + SiLU + L2Norm -> q_ub and wq_ub[Q_ROW0 + t]
                                    for hi in T.unroll(2):
                                        oi = hi * VL
                                        s0[hi] = S.vcvt(
                                            S.vld(q_win_ub[0, oi], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                        s1[hi] = S.vcvt(
                                            S.vld(q_win_ub[1, oi], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                        s2[hi] = S.vcvt(
                                            S.vld(q_win_ub[2, oi], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                        w0[hi] = S.vcvt(
                                            S.vld(cwq_ub[0, oi], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                        w1[hi] = S.vcvt(
                                            S.vld(cwq_ub[1, oi], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                        w2[hi] = S.vcvt(
                                            S.vld(cwq_ub[2, oi], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                        w3[hi] = S.vcvt(
                                            S.vld(cwq_ub[3, oi], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                    for t in range(k_ver):
                                        x0 = S.vcvt(
                                            S.vld(q_win_ub[3 + t, 0], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                        x1 = S.vcvt(
                                            S.vld(q_win_ub[3 + t, VL], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                        acc[0] = S.vmul(s0[0], w0[0], m32)
                                        acc[1] = S.vmul(s0[1], w0[1], m32)
                                        S.vmula(acc[0], s1[0], w1[0], m32)
                                        S.vmula(acc[1], s1[1], w1[1], m32)
                                        S.vmula(acc[0], s2[0], w2[0], m32)
                                        S.vmula(acc[1], s2[1], w2[1], m32)
                                        S.vmula(acc[0], x0, w3[0], m32)
                                        S.vmula(acc[1], x1, w3[1], m32)
                                        s0[0], s1[0], s2[0] = s1[0], s2[0], x0
                                        s0[1], s1[1], s2[1] = s1[1], s2[1], x1
                                        if has_conv_bias:
                                            _add_bias_128(acc, cbq_ub, m32)
                                        q0 = S.vdiv(
                                            acc[0],
                                            S.vadd(
                                                one,
                                                S.vexp(S.vneg(acc[0], m32), m32),
                                                m32,
                                            ),
                                            m32,
                                            precision="ftz_true",
                                        )
                                        q1 = S.vdiv(
                                            acc[1],
                                            S.vadd(
                                                one,
                                                S.vexp(S.vneg(acc[1], m32), m32),
                                                m32,
                                            ),
                                            m32,
                                            precision="ftz_true",
                                        )
                                        sq = S.vcadd(
                                            S.vadd(
                                                S.vmul(q0, q0, m32),
                                                S.vmul(q1, q1, m32),
                                                m32,
                                            ),
                                            m32,
                                        )
                                        inv_q = S.vdupv(
                                            S.vdiv(
                                                one,
                                                S.vsqrt(
                                                    S.vadds(sq, l2_eps_s, m32), m32
                                                ),
                                                m32,
                                                precision="ftz_true",
                                            ),
                                            m32,
                                        )
                                        qn0 = S.vmul(q0, inv_q, m32)
                                        qn1 = S.vmul(q1, inv_q, m32)
                                        S.vsts(q_ub[t, 0], qn0, m32, "NORM_B32")
                                        S.vsts(q_ub[t, VL], qn1, m32, "NORM_B32")
                                        S.vsts(
                                            wq_ub[Q_ROW0 + t, 0],
                                            S.vcvt(qn0, "bfloat16", m32),
                                            m32,
                                            "PK_B32",
                                        )
                                        S.vsts(
                                            wq_ub[Q_ROW0 + t, VL],
                                            S.vcvt(qn1, "bfloat16", m32),
                                            m32,
                                            "PK_B32",
                                        )

                                    # K Conv1d + SiLU + L2Norm -> k_ub, rk_ub
                                    for hi in T.unroll(2):
                                        oi = hi * VL
                                        s0[hi] = S.vcvt(
                                            S.vld(k_win_ub[0, oi], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                        s1[hi] = S.vcvt(
                                            S.vld(k_win_ub[1, oi], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                        s2[hi] = S.vcvt(
                                            S.vld(k_win_ub[2, oi], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                        w0[hi] = S.vcvt(
                                            S.vld(cwk_ub[0, oi], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                        w1[hi] = S.vcvt(
                                            S.vld(cwk_ub[1, oi], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                        w2[hi] = S.vcvt(
                                            S.vld(cwk_ub[2, oi], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                        w3[hi] = S.vcvt(
                                            S.vld(cwk_ub[3, oi], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                    for t in range(k_ver):
                                        x0 = S.vcvt(
                                            S.vld(k_win_ub[3 + t, 0], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                        x1 = S.vcvt(
                                            S.vld(k_win_ub[3 + t, VL], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                        acc[0] = S.vmul(s0[0], w0[0], m32)
                                        acc[1] = S.vmul(s0[1], w0[1], m32)
                                        S.vmula(acc[0], s1[0], w1[0], m32)
                                        S.vmula(acc[1], s1[1], w1[1], m32)
                                        S.vmula(acc[0], s2[0], w2[0], m32)
                                        S.vmula(acc[1], s2[1], w2[1], m32)
                                        S.vmula(acc[0], x0, w3[0], m32)
                                        S.vmula(acc[1], x1, w3[1], m32)
                                        s0[0], s1[0], s2[0] = s1[0], s2[0], x0
                                        s0[1], s1[1], s2[1] = s1[1], s2[1], x1
                                        if has_conv_bias:
                                            _add_bias_128(acc, cbk_ub, m32)
                                        k0 = S.vdiv(
                                            acc[0],
                                            S.vadd(
                                                one,
                                                S.vexp(S.vneg(acc[0], m32), m32),
                                                m32,
                                            ),
                                            m32,
                                            precision="ftz_true",
                                        )
                                        k1 = S.vdiv(
                                            acc[1],
                                            S.vadd(
                                                one,
                                                S.vexp(S.vneg(acc[1], m32), m32),
                                                m32,
                                            ),
                                            m32,
                                            precision="ftz_true",
                                        )
                                        sq = S.vcadd(
                                            S.vadd(
                                                S.vmul(k0, k0, m32),
                                                S.vmul(k1, k1, m32),
                                                m32,
                                            ),
                                            m32,
                                        )
                                        inv_k = S.vdupv(
                                            S.vdiv(
                                                one,
                                                S.vsqrt(
                                                    S.vadds(sq, l2_eps_s, m32), m32
                                                ),
                                                m32,
                                                precision="ftz_true",
                                            ),
                                            m32,
                                        )
                                        kn0 = S.vmul(k0, inv_k, m32)
                                        kn1 = S.vmul(k1, inv_k, m32)
                                        S.vsts(k_ub[t, 0], kn0, m32, "NORM_B32")
                                        S.vsts(k_ub[t, VL], kn1, m32, "NORM_B32")
                                        S.vsts(
                                            rk_ub[t, 0],
                                            S.vcvt(kn0, "bfloat16", m32),
                                            m32,
                                            "PK_B32",
                                        )
                                        S.vsts(
                                            rk_ub[t, VL],
                                            S.vcvt(kn1, "bfloat16", m32),
                                            m32,
                                            "PK_B32",
                                        )

                                    # Shared K@K^T and Q@K^T Gram matrices (k_ver <= 16)
                                    S.mem_bar("VST_VLD")
                                    dot_tmp = S.alloc_local((1,), "float32")
                                    for i_t in range(k_ver):
                                        qi0 = S.vld(q_ub[i_t, 0], "NORM")
                                        qi1 = S.vld(q_ub[i_t, VL], "NORM")
                                        ki0 = S.vld(k_ub[i_t, 0], "NORM")
                                        ki1 = S.vld(k_ub[i_t, VL], "NORM")
                                        for j_t in range(i_t + 1):
                                            kj0 = S.vld(k_ub[j_t, 0], "NORM")
                                            kj1 = S.vld(k_ub[j_t, VL], "NORM")
                                            dot_tmp[0] = S.vmul(qi0, kj0, m32)
                                            S.vmula(dot_tmp[0], qi1, kj1, m32)
                                            S.vsts(
                                                qkt_ub[i_t, j_t],
                                                S.vcadd(dot_tmp[0], m32),
                                                m1,
                                                "ONEPT_B32",
                                            )
                                            if j_t < i_t:
                                                dot_tmp[0] = S.vmul(ki0, kj0, m32)
                                                S.vmula(dot_tmp[0], ki1, kj1, m32)
                                                S.vsts(
                                                    kkt_ub[i_t, j_t],
                                                    S.vcadd(dot_tmp[0], m32),
                                                    m1,
                                                    "ONEPT_B32",
                                                )

                                T.copy(
                                    rk_ub[0:k_ver, 0:d],
                                    RecK[b_p, 0:k_ver, hk_p, 0:d],
                                    l2_cache_ctrl=L2_STORE,
                                )
                                T.copy(
                                    gc_ub[0:k_ver, 0:G],
                                    RecG[b_p, 0:k_ver, hv0_p : hv0_p + G],
                                    l2_cache_ctrl=L2_STORE,
                                )

                            # --- Per V-head (hv_p = hk_p * G + gi_p): V Conv1d + WY + optional FP32 H ---
                            v_off = Q_DIM + K_DIM + hv_p * d
                            z_off = QKV_DIM + hv_p * d
                            T.copy(
                                ConvState[
                                    slot_p, win_len - 3 : win_len, v_off : v_off + d
                                ],
                                v_win_ub[0:3, 0:d],
                            )
                            T.copy(
                                QKVZ[tok0_p : tok0_p + k_ver, v_off : v_off + d],
                                v_win_ub[3 : 3 + k_ver, 0:d],
                            )
                            if apply_norm:
                                T.copy(
                                    QKVZ[tok0_p : tok0_p + k_ver, z_off : z_off + d],
                                    z_pp[pp_p, 0:k_ver, 0:d],
                                )
                            T.copy(ConvW[0:4, v_off : v_off + d], cwv_ub)
                            if has_conv_bias:
                                T.copy(ConvBias[v_off : v_off + d], cbv_ub)
                            T.copy(
                                v_win_ub[1 : 1 + win_len, 0:d],
                                ConvState[slot_p, 0:win_len, v_off : v_off + d],
                                l2_cache_ctrl=L2_STORE,
                            )

                            with T.SimdVF():
                                m32 = S.pset(32, "PAT_ALL")
                                m1 = S.pset(32, "PAT_VL1")
                                m_kv = S.update_mask(k_ver, 32)
                                one = S.vdup(T.float32(1.0), "float32", m32)
                                zero_v = S.vdup(T.float32(0.0), "float32", m32)

                                # 1) Gather contiguous gc_head / beta_head + vector exp & A / L rows
                                for t in range(k_ver):
                                    S.vsts(
                                        gc_head_ub[t],
                                        S.vld(gc_ub[t, gi_p], "BRC_B32"),
                                        m1,
                                        "ONEPT_B32",
                                    )
                                    S.vsts(
                                        beta_head_ub[t],
                                        S.vld(beta_ub[t, gi_p], "BRC_B32"),
                                        m1,
                                        "ONEPT_B32",
                                    )
                                S.mem_bar("VST_VLD")

                                gc_vec = S.vld(gc_head_ub[0], "NORM")
                                beta_vec = S.vld(beta_head_ub[0], "NORM")
                                eg_vec = S.vexp(gc_vec, m_kv)
                                be_vec = S.vmul(beta_vec, eg_vec, m_kv)
                                S.vsts(eg_pp[pp_p, 0], eg_vec, m_kv, "NORM_B32")
                                S.vsts(be_head_ub[0], be_vec, m_kv, "NORM_B32")

                                for i_t in range(k_ver):
                                    m_row = S.update_mask(i_t + 1, 32)
                                    gi_brc = S.vld(gc_head_ub[i_t], "BRC_B32")
                                    eg_row = S.vexp(
                                        S.vsub(gi_brc, gc_vec, m_row), m_row
                                    )
                                    a_row = S.vmul(
                                        S.vld(qkt_ub[i_t, 0], "NORM"), eg_row, m_row
                                    )
                                    S.vsts(A_pp[pp_p, i_t, 0], a_row, m_row, "NORM_B32")
                                    if i_t > 0:
                                        m_strict = S.update_mask(i_t, 32)
                                        bi_brc = S.vld(beta_head_ub[i_t], "BRC_B32")
                                        l_raw = S.vmul(
                                            S.vmul(
                                                S.vld(kkt_ub[i_t, 0], "NORM"),
                                                bi_brc,
                                                m_strict,
                                            ),
                                            eg_row,
                                            m_strict,
                                        )
                                        l_row = S.vsel(l_raw, zero_v, m_strict)
                                        S.vsts(L_ub[i_t, 0], l_row, m_kv, "NORM_B32")

                                # 2) V Conv1d + SiLU and pre-scaled K_s, V_s
                                s0 = S.alloc_local((2,), "float32")
                                s1 = S.alloc_local((2,), "float32")
                                s2 = S.alloc_local((2,), "float32")
                                acc = S.alloc_local((2,), "float32")
                                w0 = S.alloc_local((2,), "float32")
                                w1 = S.alloc_local((2,), "float32")
                                w2 = S.alloc_local((2,), "float32")
                                w3 = S.alloc_local((2,), "float32")
                                for hi in T.unroll(2):
                                    oi = hi * VL
                                    s0[hi] = S.vcvt(
                                        S.vld(v_win_ub[0, oi], "UNPK_B16"),
                                        "float32",
                                        m32,
                                    )
                                    s1[hi] = S.vcvt(
                                        S.vld(v_win_ub[1, oi], "UNPK_B16"),
                                        "float32",
                                        m32,
                                    )
                                    s2[hi] = S.vcvt(
                                        S.vld(v_win_ub[2, oi], "UNPK_B16"),
                                        "float32",
                                        m32,
                                    )
                                    w0[hi] = S.vcvt(
                                        S.vld(cwv_ub[0, oi], "UNPK_B16"), "float32", m32
                                    )
                                    w1[hi] = S.vcvt(
                                        S.vld(cwv_ub[1, oi], "UNPK_B16"), "float32", m32
                                    )
                                    w2[hi] = S.vcvt(
                                        S.vld(cwv_ub[2, oi], "UNPK_B16"), "float32", m32
                                    )
                                    w3[hi] = S.vcvt(
                                        S.vld(cwv_ub[3, oi], "UNPK_B16"), "float32", m32
                                    )
                                S.mem_bar("VST_VLD")
                                for t in range(k_ver):
                                    x0 = S.vcvt(
                                        S.vld(v_win_ub[3 + t, 0], "UNPK_B16"),
                                        "float32",
                                        m32,
                                    )
                                    x1 = S.vcvt(
                                        S.vld(v_win_ub[3 + t, VL], "UNPK_B16"),
                                        "float32",
                                        m32,
                                    )
                                    acc[0] = S.vmul(s0[0], w0[0], m32)
                                    acc[1] = S.vmul(s0[1], w0[1], m32)
                                    S.vmula(acc[0], s1[0], w1[0], m32)
                                    S.vmula(acc[1], s1[1], w1[1], m32)
                                    S.vmula(acc[0], s2[0], w2[0], m32)
                                    S.vmula(acc[1], s2[1], w2[1], m32)
                                    S.vmula(acc[0], x0, w3[0], m32)
                                    S.vmula(acc[1], x1, w3[1], m32)
                                    s0[0], s1[0], s2[0] = s1[0], s2[0], x0
                                    s0[1], s1[1], s2[1] = s1[1], s2[1], x1
                                    if has_conv_bias:
                                        _add_bias_128(acc, cbv_ub, m32)
                                    v0 = S.vdiv(
                                        acc[0],
                                        S.vadd(
                                            one, S.vexp(S.vneg(acc[0], m32), m32), m32
                                        ),
                                        m32,
                                        precision="ftz_true",
                                    )
                                    v1 = S.vdiv(
                                        acc[1],
                                        S.vadd(
                                            one, S.vexp(S.vneg(acc[1], m32), m32), m32
                                        ),
                                        m32,
                                        precision="ftz_true",
                                    )
                                    bt_v = S.vld(beta_head_ub[t], "BRC_B32")
                                    bet_v = S.vld(be_head_ub[t], "BRC_B32")
                                    S.vsts(
                                        vs_ub[t, 0], S.vmul(v0, bt_v, m32), m32, "NORM_B32"
                                    )
                                    S.vsts(
                                        vs_ub[t, VL],
                                        S.vmul(v1, bt_v, m32),
                                        m32,
                                        "NORM_B32",
                                    )
                                    S.vsts(
                                        ks_ub[t, 0],
                                        S.vmul(S.vld(k_ub[t, 0], "NORM"), bet_v, m32),
                                        m32,
                                        "NORM_B32",
                                    )
                                    S.vsts(
                                        ks_ub[t, VL],
                                        S.vmul(S.vld(k_ub[t, VL], "NORM"), bet_v, m32),
                                        m32,
                                        "NORM_B32",
                                    )

                                # 3) Exact vector forward substitution T = (I + L)^{-1} (k_ver <= 16)
                                # Use compact runtime loops over T_ub (O(1) TIR size => fast compile for all k_ver).
                                if k_ver > 1:
                                    t_acc = S.alloc_local((1,), "float32")
                                    S.vsts(T_ub[0, 0], zero_v, m_kv, "NORM_B32")
                                    for i_t in range(1, k_ver):
                                        m_strict = S.update_mask(i_t, 32)
                                        t_acc[0] = S.vsel(
                                            S.vneg(
                                                S.vld(L_ub[i_t, 0], "NORM"), m_strict
                                            ),
                                            zero_v,
                                            m_strict,
                                        )
                                        for m_t in range(1, i_t):
                                            neg_lm = S.vneg(
                                                S.vld(L_ub[i_t, m_t], "BRC_B32"), m_kv
                                            )
                                            S.vmula(
                                                t_acc[0],
                                                neg_lm,
                                                S.vld(T_ub[m_t, 0], "NORM"),
                                                m_kv,
                                            )
                                        S.vsts(T_ub[i_t, 0], t_acc[0], m_kv, "NORM_B32")
                                        S.mem_bar("VST_VLD")
                                S.mem_bar("VST_VLD")

                                # 4) Form W (wq_ub[0:k_ver]) and U (u_pp[pp_p, 0:k_ver])
                                w_acc = S.alloc_local((2,), "float32")
                                u_acc = S.alloc_local((2,), "float32")
                                for i_t in range(k_ver):
                                    w_acc[0] = S.vld(ks_ub[i_t, 0], "NORM")
                                    w_acc[1] = S.vld(ks_ub[i_t, VL], "NORM")
                                    u_acc[0] = S.vld(vs_ub[i_t, 0], "NORM")
                                    u_acc[1] = S.vld(vs_ub[i_t, VL], "NORM")
                                    for j_t in range(i_t):
                                        tij = S.vld(T_ub[i_t, j_t], "BRC_B32")
                                        S.vmula(
                                            w_acc[0],
                                            S.vld(ks_ub[j_t, 0], "NORM"),
                                            tij,
                                            m32,
                                        )
                                        S.vmula(
                                            w_acc[1],
                                            S.vld(ks_ub[j_t, VL], "NORM"),
                                            tij,
                                            m32,
                                        )
                                        S.vmula(
                                            u_acc[0],
                                            S.vld(vs_ub[j_t, 0], "NORM"),
                                            tij,
                                            m32,
                                        )
                                        S.vmula(
                                            u_acc[1],
                                            S.vld(vs_ub[j_t, VL], "NORM"),
                                            tij,
                                            m32,
                                        )
                                    S.vsts(
                                        wq_ub[i_t, 0],
                                        S.vcvt(w_acc[0], "bfloat16", m32),
                                        m32,
                                        "PK_B32",
                                    )
                                    S.vsts(
                                        wq_ub[i_t, VL],
                                        S.vcvt(w_acc[1], "bfloat16", m32),
                                        m32,
                                        "PK_B32",
                                    )
                                    S.vsts(
                                        u_pp[pp_p, i_t, 0], u_acc[0], m32, "NORM_B32"
                                    )
                                    S.vsts(
                                        u_pp[pp_p, i_t, VL], u_acc[1], m32, "NORM_B32"
                                    )

                            if IS_FP32_SSM:
                                for r_blk in range(0, d, 32):
                                    T.copy(
                                        SSMState[
                                            slot_p, hv_p, r_blk : r_blk + 32, 0:d
                                        ],
                                        h_f32_tile,
                                        l2_cache_ctrl=L2_LOAD,
                                    )
                                    with T.SimdVF():
                                        m32 = S.pset(32, "PAT_ALL")
                                        for rr in range(32):
                                            S.vsts(
                                                h_bf16_ub[r_blk + rr, 0],
                                                S.vcvt(
                                                    S.vld(h_f32_tile[rr, 0], "NORM"),
                                                    "bfloat16",
                                                    m32,
                                                ),
                                                m32,
                                                "PK_B32",
                                            )
                                            S.vsts(
                                                h_bf16_ub[r_blk + rr, VL],
                                                S.vcvt(
                                                    S.vld(h_f32_tile[rr, VL], "NORM"),
                                                    "bfloat16",
                                                    m32,
                                                ),
                                                m32,
                                                "PK_B32",
                                            )

                # ================= STEP 3 (CROSS-CORE HANDOFF, DEADLOCK-FREE) =================
                if step < total_v:
                    if (step & 1) == 0:
                        T.dual_copy(wq_ub, wq_l1_0)
                        if IS_FP32_SSM:
                            T.dual_copy(h_bf16_ub, h_l1_0)
                    else:
                        T.dual_copy(wq_ub, wq_l1_1)
                        if IS_FP32_SSM:
                            T.dual_copy(h_bf16_ub, h_l1_1)

                if step >= 1 and step <= total_v:
                    if sid == 0:
                        T.copy(out0_l0c, whqh_ub)
                    else:
                        T.copy(out1_l0c, whqh_ub)

    return tilelang.compile(main, target="ascend")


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
):
    """Run TileLang 3-in-1 GDN Speculative Verify (+ optional Gated RMSNorm) on Ascend 950."""
    apply_norm = norm_weight is not None
    gate_act = normalize_activation(activation) if apply_norm else "silu"
    if not can_run_fused_gdn_verify_rmsnorm(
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
        activation=gate_act,
        conv_bias=conv_bias,
    ):
        raise ValueError(
            "Inputs do not satisfy TileLang fused_gdn_verify_rmsnorm constraints"
        )

    dev = qkvz.device
    if batch_size == 0:
        return (
            torch.empty((0, num_v_heads * head_dim), dtype=qkvz.dtype, device=dev),
            torch.empty(
                (0, k_ver, num_k_heads, head_dim), dtype=torch.bfloat16, device=dev
            ),
            torch.empty(
                (0, k_ver, num_v_heads, head_dim), dtype=torch.bfloat16, device=dev
            ),
            torch.empty((0, k_ver, num_v_heads), dtype=torch.float32, device=dev),
        )

    if workspace is not None:
        if (
            workspace.rec_k_all is None
            or workspace.rec_v_all is None
            or workspace.rec_g_all is None
            or workspace.max_bs < batch_size
            or workspace.k_ver != k_ver
            or workspace.nk != num_k_heads
            or workspace.nv != num_v_heads
            or workspace.head_dim != head_dim
        ):
            raise ValueError(
                "workspace is uninitialized or incompatible with verify shape; "
                "call workspace.ensure_allocated(...) first"
            )
        rec_k_layer = workspace.rec_k_all[linear_layer_idx]
        rec_v_layer = workspace.rec_v_all[linear_layer_idx]
        rec_g_layer = workspace.rec_g_all[linear_layer_idx]
    else:
        rec_k_layer = torch.empty(
            (batch_size, k_ver, num_k_heads, head_dim),
            dtype=torch.bfloat16,
            device=dev,
        )
        rec_v_layer = torch.empty(
            (batch_size, k_ver, num_v_heads, head_dim),
            dtype=torch.bfloat16,
            device=dev,
        )
        rec_g_layer = torch.empty(
            (batch_size, k_ver, num_v_heads),
            dtype=torch.float32,
            device=dev,
        )

    cidx_i32 = (
        cache_indices
        if cache_indices.dtype == torch.int32
        else cache_indices.to(torch.int32)
    )
    has_qsl = (
        query_start_loc is not None
        and query_start_loc.ndim == 1
        and query_start_loc.shape[0] >= batch_size + 1
    )
    qsl_i32 = (
        (
            query_start_loc
            if query_start_loc.dtype == torch.int32
            else query_start_loc.to(torch.int32)
        )
        if has_qsl
        else cidx_i32
    )

    out = torch.empty(
        (batch_size * k_ver, num_v_heads * head_dim),
        dtype=torch.bfloat16,
        device=dev,
    )
    rec_v_flat = rec_v_layer.view(rec_v_layer.shape[0], k_ver, num_v_heads * head_dim)

    num_aic, _ = get_npu_core_counts(device_index_of(qkvz))
    g_ratio = int(num_v_heads) // int(num_k_heads)
    has_conv_bias = conv_bias is not None
    scale_val = float(head_dim**-0.5) if scale is None else float(scale)

    use_packed_fast = (
        apply_norm
        and not has_conv_bias
        and ssm_states.dtype == torch.bfloat16
        and 2 <= int(k_ver) <= 4
        and 1 <= g_ratio <= 4
        and (g_ratio + 1) * int(k_ver) <= 16
    )

    if use_packed_fast:
        kernel = _compile_gdn_verify_rmsnorm_kernel(
            int(num_k_heads),
            int(num_v_heads),
            int(head_dim),
            int(k_ver),
            int(conv_states.shape[1]),
            int(num_aic),
            DTYPE_TO_TL[A_log.dtype],
            DTYPE_TO_TL[dt_bias.dtype],
            DTYPE_TO_TL[norm_weight.dtype],
            gate_act,
        )
        kernel(
            qkvz,
            ba,
            conv_weights_t,
            conv_states,
            ssm_states,
            cidx_i32,
            qsl_i32,
            A_log,
            dt_bias,
            norm_weight,
            out,
            rec_k_layer,
            rec_v_flat,
            rec_g_layer,
            int(batch_size),
            1 if has_qsl else 0,
            scale_val,
            float(eps),
            float(norm_eps),
        )
    else:
        nw_arg = norm_weight if apply_norm else conv_weights_t[0, :head_dim]
        cb_arg = conv_bias if has_conv_bias else conv_weights_t[0]
        kernel = _compile_gdn_verify_general_kernel(
            int(num_k_heads),
            int(num_v_heads),
            int(head_dim),
            int(k_ver),
            int(conv_states.shape[1]),
            int(num_aic),
            DTYPE_TO_TL[A_log.dtype],
            DTYPE_TO_TL[dt_bias.dtype],
            DTYPE_TO_TL[nw_arg.dtype],
            gate_act,
            DTYPE_TO_TL[ssm_states.dtype],
            apply_norm,
            int(qkvz.shape[1]),
            has_conv_bias,
            DTYPE_TO_TL[cb_arg.dtype],
        )
        kernel(
            qkvz,
            ba,
            conv_weights_t,
            cb_arg,
            conv_states,
            ssm_states,
            cidx_i32,
            qsl_i32,
            A_log,
            dt_bias,
            nw_arg,
            out,
            rec_k_layer,
            rec_v_flat,
            rec_g_layer,
            int(batch_size),
            1 if has_qsl else 0,
            scale_val,
            float(eps),
            float(norm_eps),
        )
    return (
        out,
        rec_k_layer[:batch_size],
        rec_v_layer[:batch_size],
        rec_g_layer[:batch_size],
    )
