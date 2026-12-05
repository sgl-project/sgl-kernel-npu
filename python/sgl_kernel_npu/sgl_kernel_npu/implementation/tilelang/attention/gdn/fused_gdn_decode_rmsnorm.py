"""TileLang-Ascend fused 3-in-1 GDN Decode operator (Ascend 950 / arch35).

Fuses single-token Gated DeltaNet decode into ONE 56-AIV kernel:
  1. Depthwise causal Conv1d (kernel=4, SiLU) + contiguous 3-DMA ConvState shift
  2. Q/K L2 normalization (with Q scaling) + GDN gating (decay, beta)
  3. Recurrent Gated Delta Rule state update (in-place BF16 SSMState [NS, NV, 128, 128])
  4. Gated RMSNorm output: RMSNorm(o, norm_weight, norm_eps) * gate(z) (silu/swish/sigmoid)

Key DaVinci v5 (dav-c310) optimizations:
  - Continuous 2-stage T.Pipelined across all (iters * G) heads with alias-free
    SSMState_in / SSMState_out, ping-ponged Conv1d/QKV buffers, and per-head
    double-buffered Out stores — eliminating inter-group pipeline drains for all G >= 1.
  - Streaming L2 hints (NOTALLOC_KEEP / NOTALLOC_CI) for large SSM states and
    L2-resident NORMAL_FV stores for ConvState and Out (consumed immediately by out_proj).
  - Hardware SFU division (precision="ftz_true") + algebraic latency hiding inside SimdVF:
    precomputes kb = k * beta and kq = <kb, q>, evaluates <s_dec, k> and <s_dec, q> in
    parallel (4 vcadds in flight across 2 rows), and fuses RMSNorm(o) * gate(z).
"""

from functools import lru_cache
from typing import Optional

import tilelang
import tilelang.ascend.language as T
import torch
from tilelang.ascend.language import simd as S

from .....operators.attention.gdn.fused_gdn_decode_rmsnorm import (
    can_run_fused_gdn_decode_rmsnorm,
)
from ...utils import get_npu_core_counts
from ._common import DTYPE_TO_TL, device_index_of, normalize_activation


@lru_cache(maxsize=64)
def _compile_gdn_decode_rmsnorm(
    nk: int,
    nv: int,
    d: int,
    num_aiv: int,
    alog_dtype: str,
    dt_bias_dtype: str,
    norm_w_dtype: str,
    gate_act: str,
    ssm_dtype: str = "bfloat16",
    win_len: int = 3,
    apply_norm: bool = True,
    in_cols: int = 0,
    has_conv_bias: bool = False,
    conv_bias_dtype: str = "bfloat16",
):
    G = nv // nk
    VL = 64
    Q_DIM = nk * d
    K_DIM = nk * d
    V_DIM = nv * d
    QKV_DIM = Q_DIM + K_DIM + V_DIM
    QKVZ_DIM = in_cols if in_cols > 0 else (QKV_DIM + V_DIM)
    GD = G * d
    INV_D = 1.0 / float(d)
    IS_FP32_SSM = ssm_dtype == "float32"
    ROW_TILE = 64 if IS_FP32_SSM else d
    N_TILES = d // ROW_TILE
    CONV_START = win_len - 3
    L2_LOAD = "NOTALLOC_KEEP"
    L2_STORE = "NOTALLOC_CI"
    L2_SMALL_ST = "NORMAL_FV"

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
    def _add_bias_128(acc, cb_ub, pp, col_off, m32):
        if has_conv_bias:
            if conv_bias_dtype == "bfloat16":
                b0 = S.vcvt(S.vld(cb_ub[pp, col_off], "UNPK_B16"), "float32", m32)
                b1 = S.vcvt(S.vld(cb_ub[pp, col_off + VL], "UNPK_B16"), "float32", m32)
            else:
                b0 = S.vld(cb_ub[pp, col_off], "NORM")
                b1 = S.vld(cb_ub[pp, col_off + VL], "NORM")
            acc[0] = S.vadd(acc[0], b0, m32)
            acc[1] = S.vadd(acc[1], b1, m32)

    @T.macro
    def conv1d_4tap_128(acc, win_ub, pp, cw_ub, col_off, m32):
        # Use literal constant indices for acc[0]/acc[1] and taps 0..3; bisheng
        # miscompiles vmula(&(acc[hi])) inside nested C++ unrolled loops.
        acc[0] = S.vmul(
            S.vcvt(S.vld(win_ub[pp, 0, col_off], "UNPK_B16"), "float32", m32),
            S.vcvt(S.vld(cw_ub[pp, 0, col_off], "UNPK_B16"), "float32", m32),
            m32,
        )
        acc[1] = S.vmul(
            S.vcvt(S.vld(win_ub[pp, 0, col_off + VL], "UNPK_B16"), "float32", m32),
            S.vcvt(S.vld(cw_ub[pp, 0, col_off + VL], "UNPK_B16"), "float32", m32),
            m32,
        )
        S.vmula(
            acc[0],
            S.vcvt(S.vld(win_ub[pp, 1, col_off], "UNPK_B16"), "float32", m32),
            S.vcvt(S.vld(cw_ub[pp, 1, col_off], "UNPK_B16"), "float32", m32),
            m32,
        )
        S.vmula(
            acc[1],
            S.vcvt(S.vld(win_ub[pp, 1, col_off + VL], "UNPK_B16"), "float32", m32),
            S.vcvt(S.vld(cw_ub[pp, 1, col_off + VL], "UNPK_B16"), "float32", m32),
            m32,
        )
        S.vmula(
            acc[0],
            S.vcvt(S.vld(win_ub[pp, 2, col_off], "UNPK_B16"), "float32", m32),
            S.vcvt(S.vld(cw_ub[pp, 2, col_off], "UNPK_B16"), "float32", m32),
            m32,
        )
        S.vmula(
            acc[1],
            S.vcvt(S.vld(win_ub[pp, 2, col_off + VL], "UNPK_B16"), "float32", m32),
            S.vcvt(S.vld(cw_ub[pp, 2, col_off + VL], "UNPK_B16"), "float32", m32),
            m32,
        )
        S.vmula(
            acc[0],
            S.vcvt(S.vld(win_ub[pp, 3, col_off], "UNPK_B16"), "float32", m32),
            S.vcvt(S.vld(cw_ub[pp, 3, col_off], "UNPK_B16"), "float32", m32),
            m32,
        )
        S.vmula(
            acc[1],
            S.vcvt(S.vld(win_ub[pp, 3, col_off + VL], "UNPK_B16"), "float32", m32),
            S.vcvt(S.vld(cw_ub[pp, 3, col_off + VL], "UNPK_B16"), "float32", m32),
            m32,
        )

    @T.macro
    def run_head_vf(
        pp,
        g_idx,
        r_off,
        do_emit_out,
        s_in,
        s_out,
        q_ub,
        k_ub,
        v_ub,
        z_ub,
        y_head_ub,
        dec_ub,
        beta_ub,
        o_ub,
        nw_ub,
        norm_eps_s,
    ):
        with T.SimdVF():
            m32 = S.pset(32, "PAT_ALL")
            m1 = S.pset(32, "PAT_VL1")
            one = S.vdup(T.float32(1.0), "float32", m32)
            q0 = S.vld(q_ub[pp, 0], "NORM")
            q1 = S.vld(q_ub[pp, VL], "NORM")
            k0 = S.vld(k_ub[pp, 0], "NORM")
            k1 = S.vld(k_ub[pp, VL], "NORM")
            dec_brc = S.vld(dec_ub[pp, g_idx], "BRC_B32")
            beta_brc = S.vld(beta_ub[pp, g_idx], "BRC_B32")

            kb0 = S.vmul(k0, beta_brc, m32)
            kb1 = S.vmul(k1, beta_brc, m32)
            kq_tmp = S.alloc_local((1,), "float32")
            kq_tmp[0] = S.vmul(kb0, q0, m32)
            S.vmula(kq_tmp[0], kb1, q1, m32)
            kq_brc = S.vdupv(S.vcadd(kq_tmp[0], m32), m32)

            st = S.alloc_local((4,), "float32")
            tk = S.alloc_local((2,), "float32")
            tq = S.alloc_local((2,), "float32")
            for r in range(0, ROW_TILE, 2):
                st[0] = S.vmul(_load_s(s_in, r, 0, m32), dec_brc, m32)
                st[1] = S.vmul(_load_s(s_in, r, VL, m32), dec_brc, m32)
                st[2] = S.vmul(_load_s(s_in, r + 1, 0, m32), dec_brc, m32)
                st[3] = S.vmul(_load_s(s_in, r + 1, VL, m32), dec_brc, m32)

                # Evaluate <s_dec, k> and <s_dec, q> in parallel (4 vcadds in flight).
                tk[0] = S.vmul(st[0], k0, m32)
                tk[1] = S.vmul(st[2], k0, m32)
                tq[0] = S.vmul(st[0], q0, m32)
                tq[1] = S.vmul(st[2], q0, m32)
                S.vmula(tk[0], st[1], k1, m32)
                S.vmula(tk[1], st[3], k1, m32)
                S.vmula(tq[0], st[1], q1, m32)
                S.vmula(tq[1], st[3], q1, m32)

                vhA_s = S.vcadd(tk[0], m32)
                vhB_s = S.vcadd(tk[1], m32)
                oqA_s = S.vcadd(tq[0], m32)
                oqB_s = S.vcadd(tq[1], m32)

                vA = S.vld(v_ub[pp, g_idx, r_off + r], "BRC_B32")
                vB = S.vld(v_ub[pp, g_idx, r_off + r + 1], "BRC_B32")
                dA = S.vsub(vA, S.vdupv(vhA_s, m32), m32)
                dB = S.vsub(vB, S.vdupv(vhB_s, m32), m32)

                # o[r_off + r] = <s_dec, q> + (v - <s_dec, k>) * <kb, q>
                S.vsts(
                    o_ub[r_off + r],
                    S.vadd(oqA_s, S.vmul(dA, kq_brc, m32), m1),
                    m1,
                    "ONEPT_B32",
                )
                S.vsts(
                    o_ub[r_off + r + 1],
                    S.vadd(oqB_s, S.vmul(dB, kq_brc, m32), m1),
                    m1,
                    "ONEPT_B32",
                )

                S.vmula(st[0], kb0, dA, m32)
                S.vmula(st[1], kb1, dA, m32)
                S.vmula(st[2], kb0, dB, m32)
                S.vmula(st[3], kb1, dB, m32)

                _store_s(s_out, r, 0, st[0], m32)
                _store_s(s_out, r, VL, st[1], m32)
                _store_s(s_out, r + 1, 0, st[2], m32)
                _store_s(s_out, r + 1, VL, st[3], m32)

            if do_emit_out:
                # Optional fused RMSNorm(o) * gate(z) directly inside the same SimdVF.
                S.mem_bar("VST_VLD")
                o0 = S.vld(o_ub[0], "NORM")
                o1 = S.vld(o_ub[VL], "NORM")
                if apply_norm:
                    if norm_w_dtype == "bfloat16":
                        w0 = S.vcvt(S.vld(nw_ub[0], "UNPK_B16"), "float32", m32)
                        w1 = S.vcvt(S.vld(nw_ub[VL], "UNPK_B16"), "float32", m32)
                    else:
                        w0 = S.vld(nw_ub[0], "NORM")
                        w1 = S.vld(nw_ub[VL], "NORM")
                    sq = S.vcadd(
                        S.vadd(S.vmul(o0, o0, m32), S.vmul(o1, o1, m32), m32), m32
                    )
                    var = S.vadds(S.vmuls(sq, T.float32(INV_D), m32), norm_eps_s, m32)
                    rstd = S.vdupv(
                        S.vdiv(one, S.vsqrt(var, m32), m32, precision="ftz_true"), m32
                    )
                    z0 = S.vcvt(S.vld(z_ub[pp, g_idx * d], "UNPK_B16"), "float32", m32)
                    z1 = S.vcvt(
                        S.vld(z_ub[pp, g_idx * d + VL], "UNPK_B16"), "float32", m32
                    )
                    denom0 = S.vadd(one, S.vexp(S.vneg(z0, m32), m32), m32)
                    denom1 = S.vadd(one, S.vexp(S.vneg(z1, m32), m32), m32)
                    if gate_act == "sigmoid":
                        gate0 = S.vdiv(one, denom0, m32, precision="ftz_true")
                        gate1 = S.vdiv(one, denom1, m32, precision="ftz_true")
                    else:
                        gate0 = S.vdiv(z0, denom0, m32, precision="ftz_true")
                        gate1 = S.vdiv(z1, denom1, m32, precision="ftz_true")
                    y0 = S.vmul(S.vmul(S.vmul(o0, rstd, m32), w0, m32), gate0, m32)
                    y1 = S.vmul(S.vmul(S.vmul(o1, rstd, m32), w1, m32), gate1, m32)
                    S.vsts(y_head_ub[0], S.vcvt(y0, "bfloat16", m32), m32, "PK_B32")
                    S.vsts(y_head_ub[VL], S.vcvt(y1, "bfloat16", m32), m32, "PK_B32")
                else:
                    S.vsts(y_head_ub[0], S.vcvt(o0, "bfloat16", m32), m32, "PK_B32")
                    S.vsts(y_head_ub[VL], S.vcvt(o1, "bfloat16", m32), m32, "PK_B32")

    @T.prim_func
    def main(
        QKVZ: T.Tensor((T.dynamic("B"), QKVZ_DIM), "bfloat16"),
        BA: T.Tensor((T.dynamic("B"), 2 * nv), "bfloat16"),
        ConvW: T.Tensor((4, QKV_DIM), "bfloat16"),
        ConvBias: T.Tensor((QKV_DIM,), conv_bias_dtype),
        ConvState: T.Tensor((T.dynamic("NS"), win_len, QKV_DIM), "bfloat16"),
        SSMState_in: T.Tensor((T.dynamic("NS"), nv, d, d), ssm_dtype),
        SSMState_out: T.Tensor((T.dynamic("NS"), nv, d, d), ssm_dtype),
        CacheIdx: T.Tensor((T.dynamic("B"),), "int32"),
        ALog: T.Tensor((nv,), alog_dtype),
        DtBias: T.Tensor((nv,), dt_bias_dtype),
        NormW: T.Tensor((d,), norm_w_dtype),
        Out: T.Tensor((T.dynamic("B"), V_DIM), "bfloat16"),
        B_s: T.int32,
        scale_s: T.float32,
        norm_eps_s: T.float32,
    ):
        with T.Kernel(num_aiv) as bx:
            nw_ub = T.alloc_shared((d,), norm_w_dtype)
            if apply_norm:
                T.copy(NormW[0:d], nw_ub)

            # 2-slot ping-ponged [old_3; new_1] windows surviving across G heads of an iteration.
            q_win_ub = T.alloc_shared((2, 4, d), "bfloat16")
            k_win_ub = T.alloc_shared((2, 4, d), "bfloat16")
            v_win_ub = T.alloc_shared((2, 4, GD), "bfloat16")
            cwq_ub = T.alloc_shared((2, 4, d), "bfloat16")
            cwk_ub = T.alloc_shared((2, 4, d), "bfloat16")
            cwv_ub = T.alloc_shared((2, 4, GD), "bfloat16")
            if has_conv_bias:
                cbq_ub = T.alloc_shared((2, d), conv_bias_dtype)
                cbk_ub = T.alloc_shared((2, d), conv_bias_dtype)
                cbv_ub = T.alloc_shared((2, GD), conv_bias_dtype)

            q_ub = T.alloc_shared((2, d), "float32")
            k_ub = T.alloc_shared((2, d), "float32")
            v_ub = T.alloc_shared((2, G, d), "float32")
            z_ub = T.alloc_shared((2, GD if apply_norm else d), "bfloat16")
            y_head_ub = T.alloc_shared((d,), "bfloat16")
            o_ub = T.alloc_shared((d,), "float32")

            b_ub = T.alloc_shared((2, VL), "bfloat16")
            a_ub = T.alloc_shared((2, VL), "bfloat16")
            alog_ub = T.alloc_shared((2, VL), alog_dtype)
            dtb_ub = T.alloc_shared((2, VL), dt_bias_dtype)
            dec_ub = T.alloc_shared((2, VL), "float32")
            beta_ub = T.alloc_shared((2, VL), "float32")

            s_in = T.alloc_shared((ROW_TILE, d), ssm_dtype)
            s_out = T.alloc_shared((ROW_TILE, d), ssm_dtype)
            T.annotate_buffer_versions({s_in: 2, s_out: 2, y_head_ub: 2})

            total_groups = B_s * nk
            iters = T.if_then_else(
                bx < total_groups,
                T.truncdiv(total_groups - bx + num_aiv - 1, num_aiv),
                0,
            )

            # Continuous 2-stage pipeline across all (iters * G * N_TILES) state tiles.
            for idx in T.Pipelined(iters * G * N_TILES, num_stages=2):
                h_idx = idx // N_TILES
                t_idx = idx % N_TILES
                r_off = t_idx * ROW_TILE
                it = h_idx // G
                g = h_idx % G
                pp = it & 1
                gid = bx + it * num_aiv
                b_idx = T.truncdiv(gid, nk)
                hk = gid % nk
                slot = CacheIdx[b_idx]
                hv0 = hk * G

                if slot >= 0:
                    if g == 0 and t_idx == 0:
                        q_off = hk * d
                        k_off = Q_DIM + hk * d
                        v_off0 = Q_DIM + K_DIM + hv0 * d
                        z_off0 = QKV_DIM + hv0 * d

                        T.copy(
                            ConvState[slot, CONV_START:win_len, q_off : q_off + d],
                            q_win_ub[pp, 0:3, 0:d],
                        )
                        T.copy(QKVZ[b_idx, q_off : q_off + d], q_win_ub[pp, 3, 0:d])
                        T.copy(
                            ConvState[slot, CONV_START:win_len, k_off : k_off + d],
                            k_win_ub[pp, 0:3, 0:d],
                        )
                        T.copy(QKVZ[b_idx, k_off : k_off + d], k_win_ub[pp, 3, 0:d])
                        T.copy(
                            ConvState[slot, CONV_START:win_len, v_off0 : v_off0 + GD],
                            v_win_ub[pp, 0:3, 0:GD],
                        )
                        T.copy(
                            QKVZ[b_idx, v_off0 : v_off0 + GD], v_win_ub[pp, 3, 0:GD]
                        )
                        if apply_norm:
                            T.copy(QKVZ[b_idx, z_off0 : z_off0 + GD], z_ub[pp, 0:GD])
                        T.copy(ConvW[0:4, q_off : q_off + d], cwq_ub[pp, 0:4, 0:d])
                        T.copy(ConvW[0:4, k_off : k_off + d], cwk_ub[pp, 0:4, 0:d])
                        T.copy(ConvW[0:4, v_off0 : v_off0 + GD], cwv_ub[pp, 0:4, 0:GD])
                        if has_conv_bias:
                            T.copy(ConvBias[q_off : q_off + d], cbq_ub[pp, 0:d])
                            T.copy(ConvBias[k_off : k_off + d], cbk_ub[pp, 0:d])
                            T.copy(ConvBias[v_off0 : v_off0 + GD], cbv_ub[pp, 0:GD])
                        T.copy(BA[b_idx, hv0 : hv0 + G], b_ub[pp, 0:G])
                        T.copy(BA[b_idx, nv + hv0 : nv + hv0 + G], a_ub[pp, 0:G])
                        T.copy(ALog[hv0 : hv0 + G], alog_ub[pp, 0:G])
                        T.copy(DtBias[hv0 : hv0 + G], dtb_ub[pp, 0:G])

                        # 3 contiguous ConvState shift stores (NORMAL_FV avoids L2 CI stalls).
                        T.copy(
                            q_win_ub[pp, 1:4, 0:d],
                            ConvState[slot, CONV_START:win_len, q_off : q_off + d],
                            l2_cache_ctrl=L2_SMALL_ST,
                        )
                        T.copy(
                            k_win_ub[pp, 1:4, 0:d],
                            ConvState[slot, CONV_START:win_len, k_off : k_off + d],
                            l2_cache_ctrl=L2_SMALL_ST,
                        )
                        T.copy(
                            v_win_ub[pp, 1:4, 0:GD],
                            ConvState[slot, CONV_START:win_len, v_off0 : v_off0 + GD],
                            l2_cache_ctrl=L2_SMALL_ST,
                        )

                        with T.SimdVF():
                            m32 = S.pset(32, "PAT_ALL")
                            m_g = S.update_mask(G, 32)
                            one = S.vdup(T.float32(1.0), "float32", m32)
                            one_g = S.vdup(T.float32(1.0), "float32", m_g)
                            twenty = S.vdup(T.float32(20.0), "float32", m_g)

                            # 1) GDN gating
                            bv = S.vcvt(S.vld(b_ub[pp, 0], "UNPK_B16"), "float32", m_g)
                            av = S.vcvt(S.vld(a_ub[pp, 0], "UNPK_B16"), "float32", m_g)
                            al = (
                                S.vcvt(
                                    S.vld(alog_ub[pp, 0], "UNPK_B16"), "float32", m_g
                                )
                                if alog_dtype == "bfloat16"
                                else S.vld(alog_ub[pp, 0], "NORM")
                            )
                            db = (
                                S.vcvt(
                                    S.vld(dtb_ub[pp, 0], "UNPK_B16"), "float32", m_g
                                )
                                if dt_bias_dtype == "bfloat16"
                                else S.vld(dtb_ub[pp, 0], "NORM")
                            )
                            sp_in = S.vadd(av, db, m_g)
                            sp = S.vsel(
                                sp_in,
                                S.vln(S.vadd(one_g, S.vexp(sp_in, m_g), m_g), m_g),
                                S.vcmp(sp_in, twenty, m_g, op="gt"),
                            )
                            dec = S.vexp(
                                S.vneg(S.vmul(S.vexp(al, m_g), sp, m_g), m_g), m_g
                            )
                            beta = S.vdiv(
                                one_g,
                                S.vadd(one_g, S.vexp(S.vneg(bv, m_g), m_g), m_g),
                                m_g,
                                precision="ftz_true",
                            )
                            S.vsts(dec_ub[pp, 0], dec, m_g, "NORM_B32")
                            S.vsts(beta_ub[pp, 0], beta, m_g, "NORM_B32")

                            # 2) Q Conv1d + SiLU + L2Norm (scaled)
                            acc = S.alloc_local((2,), "float32")
                            conv1d_4tap_128(acc, q_win_ub, pp, cwq_ub, 0, m32)
                            if has_conv_bias:
                                _add_bias_128(acc, cbq_ub, pp, 0, m32)
                            q0 = S.vdiv(
                                acc[0],
                                S.vadd(one, S.vexp(S.vneg(acc[0], m32), m32), m32),
                                m32,
                                precision="ftz_true",
                            )
                            q1 = S.vdiv(
                                acc[1],
                                S.vadd(one, S.vexp(S.vneg(acc[1], m32), m32), m32),
                                m32,
                                precision="ftz_true",
                            )
                            q_sq = S.vcadd(
                                S.vadd(S.vmul(q0, q0, m32), S.vmul(q1, q1, m32), m32),
                                m32,
                            )
                            inv_q = S.vdupv(
                                S.vmuls(
                                    S.vdiv(
                                        one,
                                        S.vsqrt(
                                            S.vadds(q_sq, T.float32(1e-6), m32), m32
                                        ),
                                        m32,
                                        precision="ftz_true",
                                    ),
                                    scale_s,
                                    m32,
                                ),
                                m32,
                            )
                            S.vsts(q_ub[pp, 0], S.vmul(q0, inv_q, m32), m32, "NORM_B32")
                            S.vsts(
                                q_ub[pp, VL], S.vmul(q1, inv_q, m32), m32, "NORM_B32"
                            )

                            # 3) K Conv1d + SiLU + L2Norm
                            conv1d_4tap_128(acc, k_win_ub, pp, cwk_ub, 0, m32)
                            if has_conv_bias:
                                _add_bias_128(acc, cbk_ub, pp, 0, m32)
                            k0 = S.vdiv(
                                acc[0],
                                S.vadd(one, S.vexp(S.vneg(acc[0], m32), m32), m32),
                                m32,
                                precision="ftz_true",
                            )
                            k1 = S.vdiv(
                                acc[1],
                                S.vadd(one, S.vexp(S.vneg(acc[1], m32), m32), m32),
                                m32,
                                precision="ftz_true",
                            )
                            k_sq = S.vcadd(
                                S.vadd(S.vmul(k0, k0, m32), S.vmul(k1, k1, m32), m32),
                                m32,
                            )
                            inv_k = S.vdupv(
                                S.vdiv(
                                    one,
                                    S.vsqrt(S.vadds(k_sq, T.float32(1e-6), m32), m32),
                                    m32,
                                    precision="ftz_true",
                                ),
                                m32,
                            )
                            S.vsts(k_ub[pp, 0], S.vmul(k0, inv_k, m32), m32, "NORM_B32")
                            S.vsts(
                                k_ub[pp, VL], S.vmul(k1, inv_k, m32), m32, "NORM_B32"
                            )

                            # 4) V Conv1d + SiLU for all G heads
                            for gi in range(G):
                                conv1d_4tap_128(acc, v_win_ub, pp, cwv_ub, gi * d, m32)
                                if has_conv_bias:
                                    _add_bias_128(acc, cbv_ub, pp, gi * d, m32)
                                v0 = S.vdiv(
                                    acc[0],
                                    S.vadd(one, S.vexp(S.vneg(acc[0], m32), m32), m32),
                                    m32,
                                    precision="ftz_true",
                                )
                                v1 = S.vdiv(
                                    acc[1],
                                    S.vadd(one, S.vexp(S.vneg(acc[1], m32), m32), m32),
                                    m32,
                                    precision="ftz_true",
                                )
                                S.vsts(v_ub[pp, gi, 0], v0, m32, "NORM_B32")
                                S.vsts(v_ub[pp, gi, VL], v1, m32, "NORM_B32")

                    # Issue SSMState_in after Conv1d VF so Conv1d never waits on 32KB HBM load.
                    T.copy(
                        SSMState_in[slot, hv0 + g, r_off : r_off + ROW_TILE, 0:d],
                        s_in,
                        l2_cache_ctrl=L2_LOAD,
                    )
                    if N_TILES == 1:
                        run_head_vf(
                            pp,
                            g,
                            0,
                            True,
                            s_in,
                            s_out,
                            q_ub,
                            k_ub,
                            v_ub,
                            z_ub,
                            y_head_ub,
                            dec_ub,
                            beta_ub,
                            o_ub,
                            nw_ub,
                            norm_eps_s,
                        )
                    else:
                        if t_idx == 0:
                            run_head_vf(
                                pp,
                                g,
                                0,
                                False,
                                s_in,
                                s_out,
                                q_ub,
                                k_ub,
                                v_ub,
                                z_ub,
                                y_head_ub,
                                dec_ub,
                                beta_ub,
                                o_ub,
                                nw_ub,
                                norm_eps_s,
                            )
                        else:
                            run_head_vf(
                                pp,
                                g,
                                ROW_TILE,
                                True,
                                s_in,
                                s_out,
                                q_ub,
                                k_ub,
                                v_ub,
                                z_ub,
                                y_head_ub,
                                dec_ub,
                                beta_ub,
                                o_ub,
                                nw_ub,
                                norm_eps_s,
                            )
                    T.copy(
                        s_out,
                        SSMState_out[slot, hv0 + g, r_off : r_off + ROW_TILE, 0:d],
                        l2_cache_ctrl=L2_STORE,
                    )
                    if t_idx == N_TILES - 1:
                        T.copy(
                            y_head_ub,
                            Out[b_idx, (hv0 + g) * d : (hv0 + g + 1) * d],
                            l2_cache_ctrl=L2_SMALL_ST,
                        )
                else:
                    if t_idx == N_TILES - 1:
                        with T.SimdVF():
                            m32 = S.pset(32, "PAT_ALL")
                            zb = S.vcvt(
                                S.vdup(T.float32(0.0), "float32", m32), "bfloat16", m32
                            )
                            S.vsts(y_head_ub[0], zb, m32, "PK_B32")
                            S.vsts(y_head_ub[VL], zb, m32, "PK_B32")
                        T.copy(
                            y_head_ub,
                            Out[b_idx, (hv0 + g) * d : (hv0 + g + 1) * d],
                            l2_cache_ctrl=L2_SMALL_ST,
                        )

    return tilelang.compile(main, target="ascend")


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
) -> torch.Tensor:
    """Run fused 3-in-1 GDN Decode (+ optional RMSNorm*gate(z)) via TileLang-Ascend."""
    if not can_run_fused_gdn_decode_rmsnorm(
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
    ):
        raise ValueError(
            "Unsupported tensor layout/shape/dtype/activation for TileLang fused_gdn_decode_rmsnorm"
        )

    nk = int(num_k_heads)
    nv = int(num_v_heads)
    d = int(ssm_state.shape[2])
    bs = int(projected_states_qkvz.shape[0])
    out = torch.empty(
        (bs, nv * d),
        dtype=projected_states_qkvz.dtype,
        device=projected_states_qkvz.device,
    )
    if bs == 0:
        return out

    if cache_indices.dtype != torch.int32:
        cache_indices = cache_indices.to(torch.int32)

    apply_norm = norm_weight is not None
    has_conv_bias = conv_bias is not None
    nw_arg = norm_weight if apply_norm else conv_weights_t[0, :d]
    cb_arg = conv_bias if has_conv_bias else conv_weights_t[0]
    scale_val = float(d**-0.5) if scale is None else float(scale)
    _, num_aiv = get_npu_core_counts(device_index_of(projected_states_qkvz))
    kernel = _compile_gdn_decode_rmsnorm(
        nk=nk,
        nv=nv,
        d=d,
        num_aiv=num_aiv,
        alog_dtype=DTYPE_TO_TL[A_log.dtype],
        dt_bias_dtype=DTYPE_TO_TL[dt_bias.dtype],
        norm_w_dtype=DTYPE_TO_TL[nw_arg.dtype],
        gate_act=normalize_activation(activation) if apply_norm else "silu",
        ssm_dtype=DTYPE_TO_TL[ssm_state.dtype],
        win_len=int(conv_state.shape[1]),
        apply_norm=apply_norm,
        in_cols=int(projected_states_qkvz.shape[1]),
        has_conv_bias=has_conv_bias,
        conv_bias_dtype=DTYPE_TO_TL[cb_arg.dtype],
    )
    kernel(
        projected_states_qkvz,
        projected_states_ba,
        conv_weights_t,
        cb_arg,
        conv_state,
        ssm_state,
        ssm_state,
        cache_indices,
        A_log,
        dt_bias,
        nw_arg,
        out,
        bs,
        scale_val,
        float(norm_eps),
    )
    return out
