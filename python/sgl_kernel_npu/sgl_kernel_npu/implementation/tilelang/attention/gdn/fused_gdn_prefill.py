"""TileLang-Ascend fused GDN Prefill operator (Ascend 950 / arch35).

Zero-Triton-dependency 2-kernel pure-TileLang pipeline on DaVinci v5 (dav-c310):
  1. Stage 0 (`_compile_gdn_prefill_stage0`): 56-AIV fused Q/K L2Norm (reading Q/K
     directly from `mixed_qkv` without copying V, double-buffered in-place UB) +
     GDN gating (`g = -exp(A_log) * softplus(a + dt_bias)`, `beta = sigmoid(b)`)
     with `S.vscatter` 2D UB transpose to contiguous `G_T [NV, T_pad]` /
     `BETA_T [NV, T_pad]` and in-kernel trailing `BT=64` zero-padding.
  2. Fused Prefill Core (`_compile_gdn_prefill_fused`): 28-AIC / 56-AIV Algebraic
     WY Fusion (`V_new = (I - P)(D_32 @ beta*(V - exp(g_c)*(K @ H^T)))`) — ZERO
     intermediate `W, U, ATTN, GCUM` HBM traffic (saves 80–724 MB HBM per call!),
     8-row panel-blocked right-looking 32x32 FP32 triangular solve (only 3 `VST_VLD`
     barriers, 2-row interleaved FMA ILP), 2-sync-round Right-to-Left WY merge,
     direct `S.vsstb` compact-NZ packing (zero `InsertNd2Nz`), double-buffered
     `T.Pipelined(nt_full, num_stages=2)` (`T.Stage(0)` prefetching K, Q, V, G, BETA),
     and overlapped `Finalize O (+ optional Gated RMSNorm) + GM Store` with `dH` GEMM.

Full scenario coverage:
  - Any `num_k_heads > 0`, `num_v_heads > 0` with `num_v_heads % num_k_heads == 0`
    (head_dim=128; Qwen4 16/32, Qwen3.8 16/48, TP=2/4, GQA=1..8, non-pow2 NK)
  - Both `bfloat16` and `float32` `ssm_states` (zero extra UB via `dh_ub` reuse)
  - `bfloat16` or `float32` for `a`, `b`, `A_log`, `dt_bias`, `norm_weight`
  - Arbitrary varlen `cu_seqlens`, empty sequences (`seq_len == 0`), negative
    `cache_indices` (`slot < 0`), trailing `pad_extra` zeroing, zero-copy unpadded
    `mixed_qkv` and `O`
  - Optional in-kernel Radix Cache single-point checkpointing (`ckpt_chunk_idx`,
    `ckpt_dst_slots`)
  - Optional fused Gated RMSNorm (`RMSNorm(o, norm_weight, norm_eps) * gate(z)`
    with `silu`/`swish`/`sigmoid` reading `z` from `z_source` at `z_offset`,
    overlapped with `dH` Cube GEMM)
"""

from functools import lru_cache
from typing import Optional

import tilelang
import tilelang.ascend.language as T
import torch
from tilelang.ascend.language import simd as S
from tilelang.layout import make_ascend_compact_nz_layout

from ...utils import get_npu_core_counts
from ._common import DTYPE_TO_TL, device_index_of, normalize_activation

_BT = 64
_D = 128
_MASK_CACHE = {}


def _get_prefill_masks(tensor: torch.Tensor):
    dev_idx = device_index_of(tensor)
    cached = _MASK_CACHE.get(dev_idx)
    if cached is not None:
        return cached
    idx = torch.arange(_BT, device=tensor.device)
    rows = idx[:, None]
    cols = idx[None, :]
    tril_le = (rows >= cols).float().contiguous()
    eye64 = (rows == cols).float().contiguous()
    _MASK_CACHE[dev_idx] = (tril_le, eye64)
    return tril_le, eye64


@T.macro
def _solve_tril_32_panel8(sid, eye_ub, L_neg_ub, A_ub, bf64_tmp, m32):
    """Exact FP32 32x32 lower-triangular inverse via 8-row panel-blocked right-looking elimination.

    Only 3 VST_VLD barriers (down from 31), 48 A_ub loads/stores (down from 496),
    2-row interleaved trailing updates (tmp[0], tmp[1]) for full FMA ILP, and direct
    BF16 write to bf64_tmp (eliminating A_ub init and trailing reload).
    """
    c_base = sid * 32
    reg8 = S.alloc_local((8,), "float32")
    tmp = S.alloc_local((2,), "float32")
    KS8 = (
        (1, (0,)),
        (2, (0, 1)),
        (3, (0, 1, 2)),
        (4, (0, 1, 2, 3)),
        (5, (0, 1, 2, 3, 4)),
        (6, (0, 1, 2, 3, 4, 5)),
        (7, (0, 1, 2, 3, 4, 5, 6)),
    )

    # Panel 0 (rows 0..7): reads directly from eye_ub (zero A_ub init)
    reg8[0] = S.vld(eye_ub[0, 0], "NORM")
    S.vsts(bf64_tmp[0, 0], S.vcvt(reg8[0], "bfloat16", m32), m32, "PK_B32")
    for r, ks in KS8:
        reg8[r] = S.vld(eye_ub[r, 0], "NORM")
        for k in ks:
            S.vmula(reg8[r], S.vld(L_neg_ub[r, c_base + k], "BRC_B32"), reg8[k], m32)
        S.vsts(bf64_tmp[r, 0], S.vcvt(reg8[r], "bfloat16", m32), m32, "PK_B32")
    for r2 in T.serial(4, 16):
        r0 = r2 * 2
        r1 = r0 + 1
        tmp[0] = S.vld(eye_ub[r0, 0], "NORM")
        tmp[1] = S.vld(eye_ub[r1, 0], "NORM")
        for k in (0, 1, 2, 3, 4, 5, 6, 7):
            S.vmula(tmp[0], S.vld(L_neg_ub[r0, c_base + k], "BRC_B32"), reg8[k], m32)
            S.vmula(tmp[1], S.vld(L_neg_ub[r1, c_base + k], "BRC_B32"), reg8[k], m32)
        S.vsts(A_ub[r0, 0], tmp[0], m32, "NORM_B32")
        S.vsts(A_ub[r1, 0], tmp[1], m32, "NORM_B32")
    S.mem_bar("VST_VLD")

    # Panel 1 (rows 8..15)
    reg8[0] = S.vld(A_ub[8, 0], "NORM")
    S.vsts(bf64_tmp[8, 0], S.vcvt(reg8[0], "bfloat16", m32), m32, "PK_B32")
    for r, ks in KS8:
        reg8[r] = S.vld(A_ub[8 + r, 0], "NORM")
        for k in ks:
            S.vmula(
                reg8[r], S.vld(L_neg_ub[8 + r, c_base + 8 + k], "BRC_B32"), reg8[k], m32
            )
        S.vsts(bf64_tmp[8 + r, 0], S.vcvt(reg8[r], "bfloat16", m32), m32, "PK_B32")
    for r2 in T.serial(8, 16):
        r0 = r2 * 2
        r1 = r0 + 1
        tmp[0] = S.vld(A_ub[r0, 0], "NORM")
        tmp[1] = S.vld(A_ub[r1, 0], "NORM")
        for k in (0, 1, 2, 3, 4, 5, 6, 7):
            S.vmula(
                tmp[0], S.vld(L_neg_ub[r0, c_base + 8 + k], "BRC_B32"), reg8[k], m32
            )
            S.vmula(
                tmp[1], S.vld(L_neg_ub[r1, c_base + 8 + k], "BRC_B32"), reg8[k], m32
            )
        S.vsts(A_ub[r0, 0], tmp[0], m32, "NORM_B32")
        S.vsts(A_ub[r1, 0], tmp[1], m32, "NORM_B32")
    S.mem_bar("VST_VLD")

    # Panel 2 (rows 16..23)
    reg8[0] = S.vld(A_ub[16, 0], "NORM")
    S.vsts(bf64_tmp[16, 0], S.vcvt(reg8[0], "bfloat16", m32), m32, "PK_B32")
    for r, ks in KS8:
        reg8[r] = S.vld(A_ub[16 + r, 0], "NORM")
        for k in ks:
            S.vmula(
                reg8[r],
                S.vld(L_neg_ub[16 + r, c_base + 16 + k], "BRC_B32"),
                reg8[k],
                m32,
            )
        S.vsts(bf64_tmp[16 + r, 0], S.vcvt(reg8[r], "bfloat16", m32), m32, "PK_B32")
    for r2 in T.serial(12, 16):
        r0 = r2 * 2
        r1 = r0 + 1
        tmp[0] = S.vld(A_ub[r0, 0], "NORM")
        tmp[1] = S.vld(A_ub[r1, 0], "NORM")
        for k in (0, 1, 2, 3, 4, 5, 6, 7):
            S.vmula(
                tmp[0], S.vld(L_neg_ub[r0, c_base + 16 + k], "BRC_B32"), reg8[k], m32
            )
            S.vmula(
                tmp[1], S.vld(L_neg_ub[r1, c_base + 16 + k], "BRC_B32"), reg8[k], m32
            )
        S.vsts(A_ub[r0, 0], tmp[0], m32, "NORM_B32")
        S.vsts(A_ub[r1, 0], tmp[1], m32, "NORM_B32")
    S.mem_bar("VST_VLD")

    # Panel 3 (rows 24..31): no trailing rows
    reg8[0] = S.vld(A_ub[24, 0], "NORM")
    S.vsts(bf64_tmp[24, 0], S.vcvt(reg8[0], "bfloat16", m32), m32, "PK_B32")
    for r, ks in KS8:
        reg8[r] = S.vld(A_ub[24 + r, 0], "NORM")
        for k in ks:
            S.vmula(
                reg8[r],
                S.vld(L_neg_ub[24 + r, c_base + 24 + k], "BRC_B32"),
                reg8[k],
                m32,
            )
        S.vsts(bf64_tmp[24 + r, 0], S.vcvt(reg8[r], "bfloat16", m32), m32, "PK_B32")
    S.mem_bar("VST_VLD")


@lru_cache(maxsize=64)
def _compile_gdn_prefill_stage0(
    nk: int,
    nv: int,
    num_aiv: int,
    a_dtype: str,
    b_dtype: str,
    alog_dtype: str,
    dt_bias_dtype: str,
    in_cols: int,
):
    D = _D
    Q_DIM = nk * D
    K_DIM = nk * D
    QKV_DIM = in_cols
    VL = 64
    R_GB = 64
    NV_TILE = 64
    NV_CHUNKS = (nv + NV_TILE - 1) // NV_TILE
    R_QK = 4 if nk >= 16 else (8 if nk >= 8 else 16)
    EPS = 1e-6

    @T.prim_func
    def tl_gdn_prefill_stage0(
        MIXED_QKV: T.Tensor((T.dynamic("T_tot"), QKV_DIM), "bfloat16"),
        A: T.Tensor((T.dynamic("T_tot"), nv), a_dtype),
        B_IN: T.Tensor((T.dynamic("T_tot"), nv), b_dtype),
        A_LOG: T.Tensor((nv,), alog_dtype),
        DT_BIAS: T.Tensor((nv,), dt_bias_dtype),
        Q_OUT: T.Tensor((T.dynamic("T_pad"), Q_DIM), "bfloat16"),
        K_OUT: T.Tensor((T.dynamic("T_pad"), K_DIM), "bfloat16"),
        G_T: T.Tensor((nv, T.dynamic("T_pad")), "float32"),
        BETA_T: T.Tensor((nv, T.dynamic("T_pad")), "bfloat16"),
        T_s: T.int32,
        T_pad_s: T.int32,
    ):
        with T.Kernel(num_aiv) as bx:
            alog_ub = T.alloc_shared((NV_TILE,), alog_dtype)
            dtb_ub = T.alloc_shared((NV_TILE,), dt_bias_dtype)
            neg_exp_a_ub = T.alloc_shared((NV_TILE,), "float32")
            dtb_f_ub = T.alloc_shared((NV_TILE,), "float32")
            a_ub = T.alloc_shared((R_GB, NV_TILE), a_dtype)
            b_ub = T.alloc_shared((R_GB, NV_TILE), b_dtype)
            g_t_ub = T.alloc_shared((NV_TILE, R_GB), "float32")
            bf_t_ub = T.alloc_shared((NV_TILE, R_GB), "float32")
            beta_t_ub = T.alloc_shared((NV_TILE, R_GB), "bfloat16")

            # In-place double-buffered q_ub / k_ub (2 buffers instead of 3, avoids 16KB stride conflict)
            q_ub = T.alloc_shared((R_QK, Q_DIM), "bfloat16")
            k_ub = T.alloc_shared((R_QK, K_DIM), "bfloat16")
            zero_pad_ub = T.alloc_shared((R_QK, Q_DIM), "bfloat16")
            T.annotate_buffer_versions({q_ub: 2, k_ub: 2})

            # Contiguous per-AIV token range [r0, r1) for spatial L2 locality
            rpp = (T_s + num_aiv - 1) // num_aiv
            r0 = bx * rpp
            r1 = T.min(r0 + rpp, T_s)
            n_rows = T.max(0, r1 - r0)

            # Pass 1: Gating + aligned vscatter UB transpose -> contiguous G_T & BETA_T bursts
            gb_iters = (n_rows + R_GB - 1) // R_GB
            for nc in T.serial(NV_CHUNKS):
                h0 = nc * NV_TILE
                nv_cur = T.min(nv - h0, NV_TILE)
                if gb_iters > 0:
                    T.copy(A_LOG[h0 : h0 + nv_cur], alog_ub[0:nv_cur])
                    T.copy(DT_BIAS[h0 : h0 + nv_cur], dtb_ub[0:nv_cur])
                    with T.SimdVF():
                        m32 = S.pset(32, "PAT_ALL")
                        al = (
                            S.vcvt(S.vld(alog_ub[0], "UNPK_B16"), "float32", m32)
                            if alog_dtype == "bfloat16"
                            else S.vld(alog_ub[0], "NORM")
                        )
                        db = (
                            S.vcvt(S.vld(dtb_ub[0], "UNPK_B16"), "float32", m32)
                            if dt_bias_dtype == "bfloat16"
                            else S.vld(dtb_ub[0], "NORM")
                        )
                        S.vsts(
                            neg_exp_a_ub[0],
                            S.vneg(S.vexp(al, m32), m32),
                            m32,
                            "NORM_B32",
                        )
                        S.vsts(dtb_f_ub[0], db, m32, "NORM_B32")

                    for it in T.serial(gb_iters):
                        rb = r0 + it * R_GB
                        rv = T.min(r1 - rb, R_GB)
                        T.copy(A[rb : rb + rv, h0 : h0 + nv_cur], a_ub[0:rv, 0:nv_cur])
                        T.copy(
                            B_IN[rb : rb + rv, h0 : h0 + nv_cur], b_ub[0:rv, 0:nv_cur]
                        )
                        with T.SimdVF():
                            m32 = S.pset(32, "PAT_ALL")
                            one = S.vdup(T.float32(1.0), "float32", m32)
                            twenty = S.vdup(T.float32(20.0), "float32", m32)
                            neg_exp_a = S.vld(neg_exp_a_ub[0], "NORM")
                            dt_b = S.vld(dtb_f_ub[0], "NORM")
                            # Element offsets h * 64 = h << 6 for [64, 64] transpose scatter
                            idx_base = S.vshls(
                                S.vci(T.int32(0), "int32"), T.int32(6), m32
                            )
                            for r in range(rv):
                                av = (
                                    S.vcvt(
                                        S.vld(a_ub[r, 0], "UNPK_B16"), "float32", m32
                                    )
                                    if a_dtype == "bfloat16"
                                    else S.vld(a_ub[r, 0], "NORM")
                                )
                                bv = (
                                    S.vcvt(
                                        S.vld(b_ub[r, 0], "UNPK_B16"), "float32", m32
                                    )
                                    if b_dtype == "bfloat16"
                                    else S.vld(b_ub[r, 0], "NORM")
                                )
                                sp_in = S.vadd(av, dt_b, m32)
                                sp_clamped = S.vmin(sp_in, twenty, m32)
                                sp = S.vsel(
                                    sp_in,
                                    S.vln(
                                        S.vadd(one, S.vexp(sp_clamped, m32), m32), m32
                                    ),
                                    S.vcmp(sp_in, twenty, m32, op="gt"),
                                )
                                g_val = S.vmul(neg_exp_a, sp, m32)
                                beta_val = S.vdiv(
                                    one,
                                    S.vadd(one, S.vexp(S.vneg(bv, m32), m32), m32),
                                    m32,
                                    precision="ftz_true",
                                )
                                idx_r = T.reinterpret(
                                    S.vadds(idx_base, T.int32(r), m32),
                                    "uint32x64",
                                )
                                S.vscatter(
                                    g_val,
                                    T.access_ptr(g_t_ub[0, 0], "w", NV_TILE * R_GB),
                                    idx_r,
                                    m32,
                                )
                                S.vscatter(
                                    beta_val,
                                    T.access_ptr(bf_t_ub[0, 0], "w", NV_TILE * R_GB),
                                    idx_r,
                                    m32,
                                )
                            S.mem_bar("VST_VLD")
                            for h in range(nv_cur):
                                S.vsts(
                                    beta_t_ub[h, 0],
                                    S.vcvt(
                                        S.vld(bf_t_ub[h, 0], "NORM"), "bfloat16", m32
                                    ),
                                    m32,
                                    "PK_B32",
                                )
                        T.copy(
                            g_t_ub[0:nv_cur, 0:rv], G_T[h0 : h0 + nv_cur, rb : rb + rv]
                        )
                        T.copy(
                            beta_t_ub[0:nv_cur, 0:rv],
                            BETA_T[h0 : h0 + nv_cur, rb : rb + rv],
                        )

            # Pass 2: Double-buffered in-place Q/K L2Norm reading directly from MIXED_QKV
            qk_iters = (n_rows + R_QK - 1) // R_QK
            for it in T.Pipelined(qk_iters, num_stages=2):
                rb = r0 + it * R_QK
                rv = T.min(r1 - rb, R_QK)
                T.assume_no_conflict(Q_OUT)
                T.assume_no_conflict(K_OUT)
                T.copy(MIXED_QKV[rb : rb + rv, 0:Q_DIM], q_ub[0:rv, 0:Q_DIM])
                T.copy(
                    MIXED_QKV[rb : rb + rv, Q_DIM : Q_DIM + K_DIM], k_ub[0:rv, 0:K_DIM]
                )
                with T.SimdVF():
                    m32 = S.pset(32, "PAT_ALL")
                    one = S.vdup(T.float32(1.0), "float32", m32)
                    for r in range(rv):
                        for hk in range(nk):
                            c0 = hk * D
                            q0 = S.vcvt(S.vld(q_ub[r, c0], "UNPK_B16"), "float32", m32)
                            q1 = S.vcvt(
                                S.vld(q_ub[r, c0 + VL], "UNPK_B16"), "float32", m32
                            )
                            q_sq = S.vcadd(
                                S.vadd(S.vmul(q0, q0, m32), S.vmul(q1, q1, m32), m32),
                                m32,
                            )
                            inv_q = S.vdupv(
                                S.vdiv(
                                    one,
                                    S.vsqrt(S.vadds(q_sq, T.float32(EPS), m32), m32),
                                    m32,
                                    precision="ftz_true",
                                ),
                                m32,
                            )
                            S.vsts(
                                q_ub[r, c0],
                                S.vcvt(S.vmul(q0, inv_q, m32), "bfloat16", m32),
                                m32,
                                "PK_B32",
                            )
                            S.vsts(
                                q_ub[r, c0 + VL],
                                S.vcvt(S.vmul(q1, inv_q, m32), "bfloat16", m32),
                                m32,
                                "PK_B32",
                            )

                            k0 = S.vcvt(S.vld(k_ub[r, c0], "UNPK_B16"), "float32", m32)
                            k1 = S.vcvt(
                                S.vld(k_ub[r, c0 + VL], "UNPK_B16"), "float32", m32
                            )
                            k_sq = S.vcadd(
                                S.vadd(S.vmul(k0, k0, m32), S.vmul(k1, k1, m32), m32),
                                m32,
                            )
                            inv_k = S.vdupv(
                                S.vdiv(
                                    one,
                                    S.vsqrt(S.vadds(k_sq, T.float32(EPS), m32), m32),
                                    m32,
                                    precision="ftz_true",
                                ),
                                m32,
                            )
                            S.vsts(
                                k_ub[r, c0],
                                S.vcvt(S.vmul(k0, inv_k, m32), "bfloat16", m32),
                                m32,
                                "PK_B32",
                            )
                            S.vsts(
                                k_ub[r, c0 + VL],
                                S.vcvt(S.vmul(k1, inv_k, m32), "bfloat16", m32),
                                m32,
                                "PK_B32",
                            )
                T.copy(q_ub[0:rv, 0:Q_DIM], Q_OUT[rb : rb + rv, 0:Q_DIM])
                T.copy(k_ub[0:rv, 0:K_DIM], K_OUT[rb : rb + rv, 0:K_DIM])

            # Pass 3: Zero trailing BT pad [T_s : T_pad_s] in-kernel (bx == 0 only)
            pad_len = T_pad_s - T_s
            if bx == 0 and pad_len > 0:
                with T.SimdVF():
                    m32 = S.pset(32, "PAT_ALL")
                    m16 = S.pset(16, "PAT_VL128")
                    m16_64 = S.pset(16, "PAT_VL64")
                    zero_f = S.vdup(T.float32(0.0), "float32", m32)
                    zero_b = S.vdup(T.bfloat16(0.0), "bfloat16", m16)
                    for h in range(NV_TILE):
                        S.vsts(g_t_ub[h, 0], zero_f, m32, "NORM_B32")
                        S.vsts(beta_t_ub[h, 0], zero_b, m16_64, "NORM_B16")
                    for r in range(R_QK):
                        for hk in range(nk):
                            S.vsts(zero_pad_ub[r, hk * D], zero_b, m16, "NORM_B16")
                for nc in T.serial(NV_CHUNKS):
                    h0 = nc * NV_TILE
                    nv_cur = T.min(nv - h0, NV_TILE)
                    T.copy(
                        g_t_ub[0:nv_cur, 0:pad_len],
                        G_T[h0 : h0 + nv_cur, T_s : T_s + pad_len],
                    )
                    T.copy(
                        beta_t_ub[0:nv_cur, 0:pad_len],
                        BETA_T[h0 : h0 + nv_cur, T_s : T_s + pad_len],
                    )
                num_pad_tiles = (pad_len + R_QK - 1) // R_QK
                for pt in T.serial(num_pad_tiles):
                    pr0 = T_s + pt * R_QK
                    prv = T.min(T_pad_s - pr0, R_QK)
                    T.copy(zero_pad_ub[0:prv, 0:Q_DIM], Q_OUT[pr0 : pr0 + prv, 0:Q_DIM])
                    T.copy(zero_pad_ub[0:prv, 0:K_DIM], K_OUT[pr0 : pr0 + prv, 0:K_DIM])

    return tilelang.compile(tl_gdn_prefill_stage0, target="ascend")


@lru_cache(maxsize=64)
def _compile_gdn_prefill_fused(
    nk: int,
    nv: int,
    num_aic: int,
    in_cols: int,
    ssm_dtype: str,
    save_ckpt: bool,
    apply_norm: bool,
    norm_w_dtype: str,
    gate_act: str,
    z_cols: int,
):
    D = _D
    BT = _BT
    GQA = nv // nk
    Q_DIM = nk * D
    K_DIM = nk * D
    V_OFF = Q_DIM + K_DIM
    ROWS = BT // 2  # 32
    HALF_D = D // 2  # 64
    VL = 64
    INV_D = 1.0 / float(D)
    scale_val = D**-0.5
    IS_FP32_SSM = ssm_dtype == "float32"

    @T.macro
    def _store_h_to_ssm(dst_slot, i_vh, SSM_out, h_ub, h_bf_ub, dh_ub):
        if IS_FP32_SSM:
            with T.SimdVF():
                m32 = S.pset(32, "PAT_ALL")
                for r in range(HALF_D):
                    lo, hi = S.vintlv(
                        S.vld(h_ub[r, 0], "NORM"), S.vld(h_ub[r, VL], "NORM")
                    )
                    S.vsts(dh_ub[r, 0], lo, m32, "NORM_B32")
                    S.vsts(dh_ub[r, VL], hi, m32, "NORM_B32")
            T.dual_copy(dh_ub, SSM_out[dst_slot, i_vh, 0:D, 0:D])
        else:
            with T.SimdVF():
                m32 = S.pset(32, "PAT_ALL")
                m16 = S.pset(16, "PAT_VL128")
                for r in range(HALF_D):
                    hb0 = S.vcvt(
                        S.vld(h_ub[r, 0], "NORM"), "bfloat16", m32, sat=False, part=0
                    )
                    hb1 = S.vcvt(
                        S.vld(h_ub[r, VL], "NORM"), "bfloat16", m32, sat=False, part=1
                    )
                    hm = S.vor(
                        T.reinterpret(hb0, "uint16x128"),
                        T.reinterpret(hb1, "uint16x128"),
                        m16,
                    )
                    S.vsts(
                        h_bf_ub[r, 0],
                        T.reinterpret(hm, "bfloat16x128"),
                        m16,
                        "NORM_B16",
                    )
            T.dual_copy(h_bf_ub, SSM_out[dst_slot, i_vh, 0:D, 0:D])

    @T.macro
    def _chunk_body(
        IS_FULL,
        sid,
        i_vh,
        t0,
        valid_rows,
        last_idx,
        O,
        Z_SRC,
        z_offset_s,
        norm_eps_s,
        nw_ub,
        h_nz_ub,
        h_l1,
        h_l0b,
        q_l1,
        k_l1,
        qk_l0a,
        kv_l0b,
        kv_l0b_t,
        lhs64_l0a,
        rhs64_l0b,
        vgated_l0a,
        a_l1,
        p_l1,
        attn_l1,
        vdiff_vn_l1,
        vgated_l1,
        tmp64_a_l0c,
        tmp64_b_l0c,
        mm128_a_l0c,
        mm128_b_l0c,
        dh_l0c,
        tril_le64_ub,
        eye_ub,
        v_in_ub,
        o_bf_ub,
        z_in_ub,
        g_ub,
        g_masked_ub,
        gcum_ub,
        beta_bf_ub,
        beta_f_ub,
        ep_ub,
        em_ub,
        eg_ub,
        dec_ub,
        kkt_p_ub,
        qk_a_ub,
        L_neg_ub,
        qh_ub,
        kh_vn_oi_ub,
        t1_ub,
        dh_ub,
        h_ub,
        bf64_tmp,
        bf64_tmp2,
        a_nz_ub,
        p_nz_ub,
        attn_nz_ub,
        nz128_a_ub,
        nz128_b_ub,
    ):
        # 1. Push H_nz -> h_l1 & launch 4 initial GEMMs + FixPipes
        T.dual_copy(h_nz_ub[0:HALF_D, 0:D], h_l1)

        T.copy(k_l1, kv_l0b)
        T.copy(k_l1, qk_l0a)
        T.gemm(qk_l0a, kv_l0b, tmp64_a_l0c, transpose_B=True, clear_accum=True)
        T.dual_copy(tmp64_a_l0c, kkt_p_ub)

        T.copy(h_l1, h_l0b)
        T.gemm(qk_l0a, h_l0b, mm128_b_l0c, transpose_B=True, clear_accum=True)
        T.dual_copy(mm128_b_l0c, kh_vn_oi_ub)

        T.copy(q_l1, qk_l0a)
        T.gemm(qk_l0a, kv_l0b, tmp64_b_l0c, transpose_B=True, clear_accum=True)
        T.dual_copy(tmp64_b_l0c, qk_a_ub)

        T.gemm(qk_l0a, h_l0b, mm128_a_l0c, transpose_B=True, clear_accum=True)
        T.dual_copy(mm128_a_l0c, qh_ub)

        # 2. Overlapped with 4 initial GEMMs: cumsum + exp + dec + shifted ep/em
        with T.SimdVF():
            m32 = S.pset(32, "PAT_ALL")
            zero_f = S.vdup(T.float32(0.0), "float32", m32)
            one_f = S.vdup(T.float32(1.0), "float32", m32)
            clamp_hi = S.vdup(T.float32(40.0), "float32", m32)
            clamp_lo = S.vdup(T.float32(-40.0), "float32", m32)

            if IS_FULL:
                g_vec = S.vld(g_ub[0], "NORM")
                beta_vec = S.vcvt(S.vld(beta_bf_ub[0], "UNPK_B16"), "float32", m32)
            else:
                vmask = S.vld(tril_le64_ub[last_idx, 0], "NORM")
                g_vec = S.vmul(S.vld(g_ub[0], "NORM"), vmask, m32)
                beta_vec = S.vmul(
                    S.vcvt(S.vld(beta_bf_ub[0], "UNPK_B16"), "float32", m32), vmask, m32
                )
            S.vsts(g_masked_ub[0], g_vec, m32, "NORM_B32")
            S.vsts(beta_f_ub[0], beta_vec, m32, "NORM_B32")
            S.mem_bar("VST_VLD")

            cs = S.alloc_local((4,), "float32")
            cs[0] = S.vld(g_masked_ub[0], "BRC_B32")
            cs[1] = zero_f
            cs[2] = zero_f
            cs[3] = zero_f
            S.vmula(
                cs[1],
                S.vld(g_masked_ub[1], "BRC_B32"),
                S.vsub(one_f, S.vld(tril_le64_ub[0, 0], "NORM"), m32),
                m32,
            )
            S.vmula(
                cs[2],
                S.vld(g_masked_ub[2], "BRC_B32"),
                S.vsub(one_f, S.vld(tril_le64_ub[1, 0], "NORM"), m32),
                m32,
            )
            S.vmula(
                cs[3],
                S.vld(g_masked_ub[3], "BRC_B32"),
                S.vsub(one_f, S.vld(tril_le64_ub[2, 0], "NORM"), m32),
                m32,
            )
            for j4 in range(4, BT, 4):
                S.vmula(
                    cs[0],
                    S.vld(g_masked_ub[j4 + 0], "BRC_B32"),
                    S.vsub(one_f, S.vld(tril_le64_ub[j4 - 1, 0], "NORM"), m32),
                    m32,
                )
                S.vmula(
                    cs[1],
                    S.vld(g_masked_ub[j4 + 1], "BRC_B32"),
                    S.vsub(one_f, S.vld(tril_le64_ub[j4 + 0, 0], "NORM"), m32),
                    m32,
                )
                S.vmula(
                    cs[2],
                    S.vld(g_masked_ub[j4 + 2], "BRC_B32"),
                    S.vsub(one_f, S.vld(tril_le64_ub[j4 + 1, 0], "NORM"), m32),
                    m32,
                )
                S.vmula(
                    cs[3],
                    S.vld(g_masked_ub[j4 + 3], "BRC_B32"),
                    S.vsub(one_f, S.vld(tril_le64_ub[j4 + 2, 0], "NORM"), m32),
                    m32,
                )
            gc_vec = S.vadd(S.vadd(cs[0], cs[1], m32), S.vadd(cs[2], cs[3], m32), m32)
            S.vsts(gcum_ub[0], gc_vec, m32, "NORM_B32")
            S.vsts(eg_ub[0], S.vexp(gc_vec, m32), m32, "NORM_B32")
            S.mem_bar("VST_VLD")

            g_last_vec = S.vld(gcum_ub[BT - 1 if IS_FULL else last_idx], "BRC_B32")
            S.vsts(dec_ub[0], S.vexpdif(g_last_vec, gc_vec, m32), m32, "NORM_B32")
            g_mid = S.vmuls(g_last_vec, T.float32(0.5), m32)
            gc_sh = S.vmin(
                S.vmax(S.vsub(gc_vec, g_mid, m32), clamp_lo, m32), clamp_hi, m32
            )
            S.vsts(ep_ub[0], S.vexp(gc_sh, m32), m32, "NORM_B32")
            S.vsts(em_ub[0], S.vexp(S.vneg(gc_sh, m32), m32), m32, "NORM_B32")

        # 3A. Build ATTN, L_neg, L_off32, qh*eg, V_diff & pack NZ
        with T.SimdVF():
            m32 = S.pset(32, "PAT_ALL")
            m16_64 = S.pset(16, "PAT_VL64")
            m16_128 = S.pset(16, "PAT_VL128")
            zero_f = S.vdup(T.float32(0.0), "float32", m32)
            zero_b16 = S.vdup(T.bfloat16(0.0), "bfloat16", m16_128)
            em_vec = S.vld(em_ub[0], "NORM")
            vd_ptr = S.make_ubuf_ptr(
                T.access_ptr(nz128_a_ub[0, 0], "w", ROWS + 1, D), "bfloat16"
            )
            nz_stride = T.int32(((ROWS + 1) << 16) | 1)
            moff_reg = S.alloc_local((1,), "float32")
            if sid == 1:
                moff_reg[0] = S.vld(tril_le64_ub[31, 0], "NORM")
            else:
                moff_reg[0] = zero_f
            vd_acc = S.alloc_local((2,), "float32")
            for r in range(ROWS):
                row_id = sid * ROWS + r
                ep_r = S.vld(ep_ub[row_id], "BRC_B32")
                beta_r = S.vld(beta_f_ub[row_id], "BRC_B32")
                eg_r = S.vld(eg_ub[row_id], "BRC_B32")
                mle = S.vld(tril_le64_ub[row_id, 0], "NORM")
                eye_r = S.vld(eye_ub[r, 0], "NORM")
                eg_le = S.vmul(S.vmul(ep_r, em_vec, m32), mle, m32)
                eg_sl = S.vsub(eg_le, eye_r, m32)

                if IS_FULL:
                    attn_f = S.vmul(S.vld(qk_a_ub[r, 0], "NORM"), eg_le, m32)
                else:
                    vrow_r = S.vld(tril_le64_ub[last_idx, row_id], "BRC_B32")
                    attn_f = S.vmul(
                        S.vmul(S.vld(qk_a_ub[r, 0], "NORM"), vrow_r, m32), eg_le, m32
                    )
                S.vsts(
                    bf64_tmp[r, 0], S.vcvt(attn_f, "bfloat16", m32), m32, "PK_B32"
                )

                l_f = S.vmul(
                    S.vmul(S.vld(kkt_p_ub[r, 0], "NORM"), beta_r, m32), eg_sl, m32
                )
                S.vsts(L_neg_ub[r, 0], S.vneg(l_f, m32), m32, "NORM_B32")
                S.vsts(
                    bf64_tmp2[r, 0],
                    S.vcvt(S.vmul(l_f, moff_reg[0], m32), "bfloat16", m32),
                    m32,
                    "PK_B32",
                )

                S.vsts(
                    qh_ub[r, 0],
                    S.vmul(S.vld(qh_ub[r, 0], "NORM"), eg_r, m32),
                    m32,
                    "NORM_B32",
                )
                S.vsts(
                    qh_ub[r, VL],
                    S.vmul(S.vld(qh_ub[r, VL], "NORM"), eg_r, m32),
                    m32,
                    "NORM_B32",
                )

                if IS_FULL or row_id < valid_rows:
                    v_lo = S.vcvt(S.vld(v_in_ub[r, 0], "UNPK_B16"), "float32", m32)
                    v_hi = S.vcvt(S.vld(v_in_ub[r, VL], "UNPK_B16"), "float32", m32)
                    ve, vo = S.vdintlv(v_lo, v_hi)
                    khe, kho = S.vld2(kh_vn_oi_ub[r, 0], "DINTLV_B32")
                    neg_eg = S.vneg(eg_r, m32)
                    vd_acc[0] = ve
                    vd_acc[1] = vo
                    S.vmula(vd_acc[0], neg_eg, khe, m32)
                    S.vmula(vd_acc[1], neg_eg, kho, m32)
                    vb0 = S.vcvt(
                        S.vmul(vd_acc[0], beta_r, m32),
                        "bfloat16",
                        m32,
                        sat=False,
                        part=0,
                    )
                    vb1 = S.vcvt(
                        S.vmul(vd_acc[1], beta_r, m32),
                        "bfloat16",
                        m32,
                        sat=False,
                        part=1,
                    )
                    vm = S.vor(
                        T.reinterpret(vb0, "uint16x128"),
                        T.reinterpret(vb1, "uint16x128"),
                        m16_128,
                    )
                    vd_ptr = S.vsstb(
                        T.reinterpret(vm, "bfloat16x128"),
                        vd_ptr,
                        nz_stride,
                        m16_128,
                        update=True,
                    )
                else:
                    vd_ptr = S.vsstb(
                        zero_b16, vd_ptr, nz_stride, m16_128, update=True
                    )
            S.mem_bar("VST_VLD")

            attn_ptr = S.make_ubuf_ptr(
                T.access_ptr(attn_nz_ub[0, 0], "w", ROWS + 1, BT), "bfloat16"
            )
            p_ptr = S.make_ubuf_ptr(
                T.access_ptr(p_nz_ub[0, 0], "w", ROWS + 1, BT), "bfloat16"
            )
            for r in range(ROWS):
                attn_ptr = S.vsstb(
                    S.vld(bf64_tmp[r, 0], "NORM"),
                    attn_ptr,
                    nz_stride,
                    m16_64,
                    update=True,
                )
                p_ptr = S.vsstb(
                    S.vld(bf64_tmp2[r, 0], "NORM"),
                    p_ptr,
                    nz_stride,
                    m16_64,
                    update=True,
                )

        # Overlap ATTN, L_off32, V_diff UB->L1 with 3-barrier panel8 solve
        T.dual_copy(attn_nz_ub[0:ROWS, 0:BT], attn_l1)
        T.dual_copy(p_nz_ub[0:ROWS, 0:BT], p_l1)
        T.dual_copy(nz128_a_ub[0:ROWS, 0:D], vdiff_vn_l1)

        # 3B. Exact 32x32 panel-blocked right-looking triangular solve
        with T.SimdVF():
            m32 = S.pset(32, "PAT_ALL")
            m16_64 = S.pset(16, "PAT_VL64")
            nz_stride = T.int32(((ROWS + 1) << 16) | 1)
            _solve_tril_32_panel8(sid, eye_ub, L_neg_ub, qk_a_ub, bf64_tmp, m32)
            a_ptr = S.make_ubuf_ptr(
                T.access_ptr(a_nz_ub[0, 0], "w", ROWS + 1, BT), "bfloat16"
            )
            for r in range(ROWS):
                a_ptr = S.vsstb(
                    S.vld(bf64_tmp[r, 0], "NORM"),
                    a_ptr,
                    nz_stride,
                    m16_64,
                    update=True,
                )

        T.dual_copy(a_nz_ub[0:ROWS, 0:BT], a_l1)

        # Overlap Z_SRC load (into dead L_neg_ub view z_in_ub!) behind Steps 4 & 5!
        if apply_norm:
            if IS_FULL:
                T.dual_copy(
                    Z_SRC[
                        t0 : t0 + BT,
                        z_offset_s + i_vh * D : z_offset_s + (i_vh + 1) * D,
                    ],
                    z_in_ub,
                )
            else:
                aiv_r0_z = sid * ROWS
                aiv_valid_z = T.max(0, T.min(valid_rows - aiv_r0_z, ROWS))
                if aiv_valid_z > 0:
                    T.copy(
                        Z_SRC[
                            t0 + aiv_r0_z : t0 + aiv_r0_z + aiv_valid_z,
                            z_offset_s + i_vh * D : z_offset_s + (i_vh + 1) * D,
                        ],
                        z_in_ub[0:aiv_valid_z, 0:D],
                    )

        # 4. Right-to-Left WY merge (only 2 sync rounds, never materializes A_final!)
        # 4A: P = D_32 @ L_off32, T1 = D_32 @ V_diff (shared D_32 in lhs64_l0a)
        T.copy(a_l1, lhs64_l0a)
        T.copy(p_l1, rhs64_l0b, transpose=True)
        T.gemm(lhs64_l0a, rhs64_l0b, tmp64_a_l0c, transpose_B=True, clear_accum=True)
        T.dual_copy(tmp64_a_l0c, kkt_p_ub)

        T.copy(vdiff_vn_l1, kv_l0b_t, transpose=True)
        T.gemm(lhs64_l0a, kv_l0b_t, mm128_a_l0c, transpose_B=True, clear_accum=True)
        T.dual_copy(mm128_a_l0c, t1_ub)

        with T.SimdVF():
            m32 = S.pset(32, "PAT_ALL")
            m16_64 = S.pset(16, "PAT_VL64")
            m16_128 = S.pset(16, "PAT_VL128")
            t1_ptr = S.make_ubuf_ptr(
                T.access_ptr(nz128_a_ub[0, 0], "w", ROWS + 1, D), "bfloat16"
            )
            nz_stride = T.int32(((ROWS + 1) << 16) | 1)
            for r in range(ROWS):
                S.vsts(
                    bf64_tmp[r, 0],
                    S.vcvt(S.vld(kkt_p_ub[r, 0], "NORM"), "bfloat16", m32),
                    m32,
                    "PK_B32",
                )
                v0, v1 = S.vld2(t1_ub[r, 0], "DINTLV_B32")
                b0 = S.vcvt(v0, "bfloat16", m32, sat=False, part=0)
                b1 = S.vcvt(v1, "bfloat16", m32, sat=False, part=1)
                bm = S.vor(
                    T.reinterpret(b0, "uint16x128"),
                    T.reinterpret(b1, "uint16x128"),
                    m16_128,
                )
                t1_ptr = S.vsstb(
                    T.reinterpret(bm, "bfloat16x128"),
                    t1_ptr,
                    nz_stride,
                    m16_128,
                    update=True,
                )
            S.mem_bar("VST_VLD")
            p_ptr = S.make_ubuf_ptr(
                T.access_ptr(p_nz_ub[0, 0], "w", ROWS + 1, BT), "bfloat16"
            )
            for r in range(ROWS):
                p_ptr = S.vsstb(
                    S.vld(bf64_tmp[r, 0], "NORM"),
                    p_ptr,
                    nz_stride,
                    m16_64,
                    update=True,
                )

        T.dual_copy(p_nz_ub[0:ROWS, 0:BT], p_l1)
        T.dual_copy(nz128_a_ub[0:ROWS, 0:D], vdiff_vn_l1)

        # 4B: PT1 = P @ T1 -> V_new = T1 - PT1 & V_gated = V_new * dec
        T.copy(p_l1, lhs64_l0a)
        T.copy(vdiff_vn_l1, kv_l0b_t, transpose=True)
        T.gemm(lhs64_l0a, kv_l0b_t, mm128_a_l0c, transpose_B=True, clear_accum=True)
        T.dual_copy(mm128_a_l0c, kh_vn_oi_ub)

        with T.SimdVF():
            m32 = S.pset(32, "PAT_ALL")
            m16 = S.pset(16, "PAT_VL128")
            vn_ptr = S.make_ubuf_ptr(
                T.access_ptr(nz128_a_ub[0, 0], "w", ROWS + 1, D), "bfloat16"
            )
            vg_ptr = S.make_ubuf_ptr(
                T.access_ptr(nz128_b_ub[0, 0], "w", ROWS + 1, D), "bfloat16"
            )
            nz_stride = T.int32(((ROWS + 1) << 16) | 1)
            zero_b16 = S.vdup(T.bfloat16(0.0), "bfloat16", m16)
            for r in range(ROWS):
                row_id = sid * ROWS + r
                if IS_FULL or row_id < valid_rows:
                    dec_r = S.vld(dec_ub[row_id], "BRC_B32")
                    t1e, t1o = S.vld2(t1_ub[r, 0], "DINTLV_B32")
                    pte, pto = S.vld2(kh_vn_oi_ub[r, 0], "DINTLV_B32")
                    v0 = S.vsub(t1e, pte, m32)
                    v1 = S.vsub(t1o, pto, m32)
                    vn_bf0 = S.vcvt(v0, "bfloat16", m32, sat=False, part=0)
                    vn_bf1 = S.vcvt(v1, "bfloat16", m32, sat=False, part=1)
                    vn_m = S.vor(
                        T.reinterpret(vn_bf0, "uint16x128"),
                        T.reinterpret(vn_bf1, "uint16x128"),
                        m16,
                    )
                    vn_ptr = S.vsstb(
                        T.reinterpret(vn_m, "bfloat16x128"),
                        vn_ptr,
                        nz_stride,
                        m16,
                        update=True,
                    )

                    vg_bf0 = S.vcvt(
                        S.vmul(v0, dec_r, m32), "bfloat16", m32, sat=False, part=0
                    )
                    vg_bf1 = S.vcvt(
                        S.vmul(v1, dec_r, m32), "bfloat16", m32, sat=False, part=1
                    )
                    vg_m = S.vor(
                        T.reinterpret(vg_bf0, "uint16x128"),
                        T.reinterpret(vg_bf1, "uint16x128"),
                        m16,
                    )
                    vg_ptr = S.vsstb(
                        T.reinterpret(vg_m, "bfloat16x128"),
                        vg_ptr,
                        nz_stride,
                        m16,
                        update=True,
                    )
                else:
                    vn_ptr = S.vsstb(zero_b16, vn_ptr, nz_stride, m16, update=True)
                    vg_ptr = S.vsstb(zero_b16, vg_ptr, nz_stride, m16, update=True)

        T.dual_copy(nz128_a_ub[0:ROWS, 0:D], vdiff_vn_l1)
        T.dual_copy(nz128_b_ub[0:ROWS, 0:D], vgated_l1)

        # 5. Overlap Finalize O (+ optional Gated RMSNorm) + GM Store with dH GEMM!
        T.copy(attn_l1, lhs64_l0a)
        T.copy(vdiff_vn_l1, kv_l0b_t, transpose=True)
        T.gemm(lhs64_l0a, kv_l0b_t, mm128_a_l0c, transpose_B=True, clear_accum=True)
        T.dual_copy(mm128_a_l0c, kh_vn_oi_ub)

        T.copy(vgated_l1, vgated_l0a, transpose=True)
        T.copy(k_l1, kv_l0b_t, transpose=True)
        T.gemm(vgated_l0a, kv_l0b_t, dh_l0c, transpose_B=True, clear_accum=True)

        if apply_norm:
            with T.SimdVF():
                m32 = S.pset(32, "PAT_ALL")
                one_f = S.vdup(T.float32(1.0), "float32", m32)
                w0 = (
                    S.vcvt(S.vld(nw_ub[0], "UNPK_B16"), "float32", m32)
                    if norm_w_dtype == "bfloat16"
                    else S.vld(nw_ub[0], "NORM")
                )
                w1 = (
                    S.vcvt(S.vld(nw_ub[VL], "UNPK_B16"), "float32", m32)
                    if norm_w_dtype == "bfloat16"
                    else S.vld(nw_ub[VL], "NORM")
                )
                for r in range(ROWS):
                    row_id = sid * ROWS + r
                    if IS_FULL or row_id < valid_rows:
                        o0 = S.vmuls(
                            S.vadd(
                                S.vld(qh_ub[r, 0], "NORM"),
                                S.vld(kh_vn_oi_ub[r, 0], "NORM"),
                                m32,
                            ),
                            T.float32(scale_val),
                            m32,
                        )
                        o1 = S.vmuls(
                            S.vadd(
                                S.vld(qh_ub[r, VL], "NORM"),
                                S.vld(kh_vn_oi_ub[r, VL], "NORM"),
                                m32,
                            ),
                            T.float32(scale_val),
                            m32,
                        )
                        sq = S.vcadd(
                            S.vadd(S.vmul(o0, o0, m32), S.vmul(o1, o1, m32), m32), m32
                        )
                        var = S.vadds(
                            S.vmuls(sq, T.float32(INV_D), m32), norm_eps_s, m32
                        )
                        rstd = S.vdupv(
                            S.vdiv(one_f, S.vsqrt(var, m32), m32, precision="ftz_true"),
                            m32,
                        )
                        z0 = S.vcvt(
                            S.vld(z_in_ub[r, 0], "UNPK_B16"), "float32", m32
                        )
                        z1 = S.vcvt(
                            S.vld(z_in_ub[r, VL], "UNPK_B16"), "float32", m32
                        )
                        denom0 = S.vadd(one_f, S.vexp(S.vneg(z0, m32), m32), m32)
                        denom1 = S.vadd(one_f, S.vexp(S.vneg(z1, m32), m32), m32)
                        if gate_act == "sigmoid":
                            gate0 = S.vdiv(one_f, denom0, m32, precision="ftz_true")
                            gate1 = S.vdiv(one_f, denom1, m32, precision="ftz_true")
                        else:
                            gate0 = S.vdiv(z0, denom0, m32, precision="ftz_true")
                            gate1 = S.vdiv(z1, denom1, m32, precision="ftz_true")
                        y0 = S.vmul(
                            S.vmul(S.vmul(o0, rstd, m32), w0, m32), gate0, m32
                        )
                        y1 = S.vmul(
                            S.vmul(S.vmul(o1, rstd, m32), w1, m32), gate1, m32
                        )
                        S.vsts(
                            o_bf_ub[r, 0], S.vcvt(y0, "bfloat16", m32), m32, "PK_B32"
                        )
                        S.vsts(
                            o_bf_ub[r, VL], S.vcvt(y1, "bfloat16", m32), m32, "PK_B32"
                        )
        else:
            with T.SimdVF():
                m32 = S.pset(32, "PAT_ALL")
                for r in range(ROWS):
                    for c in range(0, D, VL):
                        o_f = S.vmuls(
                            S.vadd(
                                S.vld(qh_ub[r, c], "NORM"),
                                S.vld(kh_vn_oi_ub[r, c], "NORM"),
                                m32,
                            ),
                            T.float32(scale_val),
                            m32,
                        )
                        S.vsts(
                            o_bf_ub[r, c], S.vcvt(o_f, "bfloat16", m32), m32, "PK_B32"
                        )

        if IS_FULL:
            T.dual_copy(o_bf_ub, O[t0 : t0 + BT, i_vh * D : (i_vh + 1) * D])
        else:
            aiv_r0 = sid * ROWS
            aiv_valid = T.max(0, T.min(valid_rows - aiv_r0, ROWS))
            if aiv_valid > 0:
                T.copy(
                    o_bf_ub[0:aiv_valid, 0:D],
                    O[t0 + aiv_r0 : t0 + aiv_r0 + aiv_valid, i_vh * D : (i_vh + 1) * D],
                )

        T.dual_copy(dh_l0c, dh_ub)

        # 6. Update H in UB with S.vmula FMA & pack H_nz for next chunk
        with T.SimdVF():
            m32 = S.pset(32, "PAT_ALL")
            m16 = S.pset(16, "PAT_VL128")
            g_dec_h = S.vld(eg_ub[BT - 1 if IS_FULL else last_idx], "BRC_B32")
            h_nz_ptr = S.make_ubuf_ptr(
                T.access_ptr(h_nz_ub[0, 0], "w", HALF_D + 1, D), "bfloat16"
            )
            h_stride = T.int32(((HALF_D + 1) << 16) | 1)
            h_acc = S.alloc_local((2,), "float32")
            for r in range(HALF_D):
                dh0, dh1 = S.vld2(dh_ub[r, 0], "DINTLV_B32")
                h_acc[0] = dh0
                h_acc[1] = dh1
                S.vmula(h_acc[0], S.vld(h_ub[r, 0], "NORM"), g_dec_h, m32)
                S.vmula(h_acc[1], S.vld(h_ub[r, VL], "NORM"), g_dec_h, m32)
                S.vsts(h_ub[r, 0], h_acc[0], m32, "NORM_B32")
                S.vsts(h_ub[r, VL], h_acc[1], m32, "NORM_B32")
                hb0 = S.vcvt(h_acc[0], "bfloat16", m32, sat=False, part=0)
                hb1 = S.vcvt(h_acc[1], "bfloat16", m32, sat=False, part=1)
                hm = S.vor(
                    T.reinterpret(hb0, "uint16x128"),
                    T.reinterpret(hb1, "uint16x128"),
                    m16,
                )
                h_nz_ptr = S.vsstb(
                    T.reinterpret(hm, "bfloat16x128"),
                    h_nz_ptr,
                    h_stride,
                    m16,
                    update=True,
                )

    @T.prim_func
    def tl_fused_gdn_prefill(
        Q: T.Tensor((T.dynamic("T_pad"), nk * D), "bfloat16"),
        K: T.Tensor((T.dynamic("T_pad"), nk * D), "bfloat16"),
        MIXED_QKV: T.Tensor((T.dynamic("T_tot"), in_cols), "bfloat16"),
        G_T: T.Tensor((nv, T.dynamic("T_pad")), "float32"),
        BETA_T: T.Tensor((nv, T.dynamic("T_pad")), "bfloat16"),
        SSM_in: T.Tensor((T.dynamic("NUM_SLOTS"), nv, D, D), ssm_dtype),
        SSM_out: T.Tensor((T.dynamic("NUM_SLOTS"), nv, D, D), ssm_dtype),
        CACHE_IDX: T.Tensor((T.dynamic("B_dim"),), "int32"),
        CU: T.Tensor((T.dynamic("B_p1"),), "int32"),
        CKPT_IDX: T.Tensor((T.dynamic("B_dim"),), "int32"),
        CKPT_DST: T.Tensor((T.dynamic("B_dim"),), "int32"),
        TRIL_LE: T.Tensor((BT, BT), "float32"),
        EYE64: T.Tensor((BT, BT), "float32"),
        Z_SRC: T.Tensor((T.dynamic("T_z"), z_cols), "bfloat16"),
        NORM_W: T.Tensor((D,), norm_w_dtype),
        O: T.Tensor((T.dynamic("T_tot"), nv * D), "bfloat16"),
        B_scalar: T.int32,
        z_offset_s: T.int32,
        norm_eps_s: T.float32,
    ):
        with T.MixedKernel(num_aic, sids=2) as (bx, sid):
            # L1 (152 KB with double-buffered q_l1, k_l1 << 512 KB)
            h_l1 = T.alloc_l1((D, D), "bfloat16")
            q_l1 = T.alloc_l1((BT, D), "bfloat16")
            k_l1 = T.alloc_l1((BT, D), "bfloat16")
            a_l1 = T.alloc_l1((BT, BT), "bfloat16")
            p_l1 = T.alloc_l1((BT, BT), "bfloat16")
            attn_l1 = T.alloc_l1((BT, BT), "bfloat16")
            vdiff_vn_l1 = T.alloc_l1((BT, D), "bfloat16")
            vgated_l1 = T.alloc_l1((BT, D), "bfloat16")

            # L0A / L0B
            qk_l0a = T.alloc_l0a((BT, D), "bfloat16")
            lhs64_l0a = T.alloc_l0a((BT, BT), "bfloat16")
            vgated_l0a = T.alloc_l0a((D, BT), "bfloat16")
            h_l0b = T.alloc_l0b((D, D), "bfloat16")
            rhs64_l0b = T.alloc_l0b((BT, BT), "bfloat16")
            kv_l0b = T.alloc_l0b((BT, D), "bfloat16")
            kv_l0b_t = T.view(kv_l0b, shape=(D, BT), dtype="bfloat16")

            # L0C
            tmp64_a_l0c = T.alloc_l0c((BT, BT), "float32")
            tmp64_b_l0c = T.alloc_l0c((BT, BT), "float32")
            mm128_a_l0c = T.alloc_l0c((BT, D), "float32")
            mm128_b_l0c = T.alloc_l0c((BT, D), "float32")
            dh_l0c = T.alloc_l0c((D, D), "float32")

            # UB
            h_ub = T.alloc_shared((HALF_D, D), "float32")
            h_nz_ub = T.alloc_shared((HALF_D + 1, D), "bfloat16")
            tril_le64_ub = T.alloc_shared((BT, BT), "float32")
            eye_ub = T.alloc_shared((ROWS, BT), "float32")
            nw_ub = T.alloc_shared((D,), norm_w_dtype)

            dh_ub = T.alloc_shared((HALF_D, D), "float32")
            kkt_p_ub = T.alloc_shared((ROWS, BT), "float32")
            qk_a_ub = T.alloc_shared((ROWS, BT), "float32")
            L_neg_ub = T.alloc_shared((ROWS, BT), "float32")
            qh_ub = T.alloc_shared((ROWS, D), "float32")
            h_bf_ub = T.view(qh_ub, shape=(HALF_D, D), dtype="bfloat16")
            kh_vn_oi_ub = T.alloc_shared((ROWS, D), "float32")
            t1_ub = T.alloc_shared((ROWS, D), "float32")
            v_in_ub = T.alloc_shared((ROWS, D), "bfloat16")
            o_bf_ub = T.view(kkt_p_ub, shape=(ROWS, D), dtype="bfloat16")
            z_in_ub = T.view(L_neg_ub, shape=(ROWS, D), dtype="bfloat16")
            bf64_tmp = T.alloc_shared((ROWS, BT), "bfloat16")
            bf64_tmp2 = T.alloc_shared((ROWS, BT), "bfloat16")

            a_nz_ub = T.alloc_shared((ROWS + 1, BT), "bfloat16")
            p_nz_ub = T.alloc_shared((ROWS + 1, BT), "bfloat16")
            attn_nz_ub = T.alloc_shared((ROWS + 1, BT), "bfloat16")
            nz128_a_ub = T.alloc_shared((ROWS + 1, D), "bfloat16")
            nz128_b_ub = T.alloc_shared((ROWS + 1, D), "bfloat16")

            g_ub = T.alloc_shared((BT,), "float32")
            g_masked_ub = T.alloc_shared((BT,), "float32")
            gcum_ub = T.alloc_shared((BT,), "float32")
            beta_bf_ub = T.alloc_shared((BT,), "bfloat16")
            beta_f_ub = T.alloc_shared((BT,), "float32")
            ep_ub = T.alloc_shared((BT,), "float32")
            em_ub = T.alloc_shared((BT,), "float32")
            eg_ub = T.alloc_shared((BT,), "float32")
            dec_ub = T.alloc_shared((BT,), "float32")

            T.annotate_layout(
                {
                    h_nz_ub: make_ascend_compact_nz_layout(h_nz_ub),
                    a_nz_ub: make_ascend_compact_nz_layout(a_nz_ub),
                    p_nz_ub: make_ascend_compact_nz_layout(p_nz_ub),
                    attn_nz_ub: make_ascend_compact_nz_layout(attn_nz_ub),
                    nz128_a_ub: make_ascend_compact_nz_layout(nz128_a_ub),
                    nz128_b_ub: make_ascend_compact_nz_layout(nz128_b_ub),
                }
            )
            T.annotate_buffer_versions(
                {
                    q_l1: 2,
                    k_l1: 2,
                    v_in_ub: 2,
                    g_ub: 2,
                    beta_bf_ub: 2,
                }
            )

            T.copy(TRIL_LE[0:BT, 0:BT], tril_le64_ub)
            T.dual_copy(EYE64[0:BT, 0:BT], eye_ub)
            if apply_norm:
                T.copy(NORM_W[0:D], nw_ub)

            total_tasks = B_scalar * nv
            num_iters = (total_tasks + num_aic - 1) // num_aic
            for it in T.serial(num_iters):
                task_id = bx + it * num_aic
                if task_id < total_tasks:
                    i_n = task_id // nv
                    i_vh = task_id % nv
                    i_kh = i_vh // GQA

                    bos = CU[i_n]
                    eos = CU[i_n + 1]
                    seq_len = eos - bos
                    nt_full = seq_len // BT
                    rem = seq_len - nt_full * BT
                    slot = CACHE_IDX[i_n]
                    c_chk = CKPT_IDX[i_n] if save_ckpt else T.int32(-1)
                    c_dst = CKPT_DST[i_n] if save_ckpt else T.int32(-1)

                    if slot >= 0 and seq_len > 0:
                        if IS_FP32_SSM:
                            T.dual_copy(SSM_in[slot, i_vh, 0:D, 0:D], dh_ub)
                            with T.SimdVF():
                                m32 = S.pset(32, "PAT_ALL")
                                m16 = S.pset(16, "PAT_VL128")
                                h_nz_ptr = S.make_ubuf_ptr(
                                    T.access_ptr(h_nz_ub[0, 0], "w", HALF_D + 1, D),
                                    "bfloat16",
                                )
                                h_stride = T.int32(((HALF_D + 1) << 16) | 1)
                                for r in range(HALF_D):
                                    he, ho = S.vld2(dh_ub[r, 0], "DINTLV_B32")
                                    S.vsts(h_ub[r, 0], he, m32, "NORM_B32")
                                    S.vsts(h_ub[r, VL], ho, m32, "NORM_B32")
                                    hb0 = S.vcvt(
                                        he, "bfloat16", m32, sat=False, part=0
                                    )
                                    hb1 = S.vcvt(
                                        ho, "bfloat16", m32, sat=False, part=1
                                    )
                                    hm = S.vor(
                                        T.reinterpret(hb0, "uint16x128"),
                                        T.reinterpret(hb1, "uint16x128"),
                                        m16,
                                    )
                                    h_nz_ptr = S.vsstb(
                                        T.reinterpret(hm, "bfloat16x128"),
                                        h_nz_ptr,
                                        h_stride,
                                        m16,
                                        update=True,
                                    )
                        else:
                            T.dual_copy(SSM_in[slot, i_vh, 0:D, 0:D], h_bf_ub)
                            with T.SimdVF():
                                m32 = S.pset(32, "PAT_ALL")
                                m16 = S.pset(16, "PAT_VL128")
                                h_nz_ptr = S.make_ubuf_ptr(
                                    T.access_ptr(h_nz_ub[0, 0], "w", HALF_D + 1, D),
                                    "bfloat16",
                                )
                                h_stride = T.int32(((HALF_D + 1) << 16) | 1)
                                for r in range(HALF_D):
                                    hb = S.vld(h_bf_ub[r, 0], "NORM")
                                    h_nz_ptr = S.vsstb(
                                        hb, h_nz_ptr, h_stride, m16, update=True
                                    )
                                    lo = S.vcvt(
                                        S.vld(h_bf_ub[r, 0], "UNPK_B16"), "float32", m32
                                    )
                                    hi = S.vcvt(
                                        S.vld(h_bf_ub[r, VL], "UNPK_B16"),
                                        "float32",
                                        m32,
                                    )
                                    he, ho = S.vdintlv(lo, hi)
                                    S.vsts(h_ub[r, 0], he, m32, "NORM_B32")
                                    S.vsts(h_ub[r, VL], ho, m32, "NORM_B32")

                        # Full 64-token chunks: double-buffered T.Stage(0) prefetch + T.Stage(1) compute
                        for i_t in T.Pipelined(
                            nt_full, num_stages=2, annotations={"enable_offset": True}
                        ):
                            t0 = bos + i_t * BT
                            T.assume_no_conflict(O)
                            T.assume_no_conflict(SSM_out)
                            with T.Stage(0):
                                T.copy(K[t0 : t0 + BT, i_kh * D : (i_kh + 1) * D], k_l1)
                                T.copy(Q[t0 : t0 + BT, i_kh * D : (i_kh + 1) * D], q_l1)
                                T.dual_copy(
                                    MIXED_QKV[
                                        t0 : t0 + BT,
                                        V_OFF + i_vh * D : V_OFF + (i_vh + 1) * D,
                                    ],
                                    v_in_ub,
                                )
                                T.copy(G_T[i_vh, t0 : t0 + BT], g_ub)
                                T.copy(BETA_T[i_vh, t0 : t0 + BT], beta_bf_ub)
                            with T.Stage(1):
                                if save_ckpt:
                                    if c_dst >= 0 and i_t == c_chk:
                                        _store_h_to_ssm(
                                            c_dst, i_vh, SSM_out, h_ub, h_bf_ub, dh_ub
                                        )
                                _chunk_body(
                                    True,
                                    sid,
                                    i_vh,
                                    t0,
                                    BT,
                                    BT - 1,
                                    O,
                                    Z_SRC,
                                    z_offset_s,
                                    norm_eps_s,
                                    nw_ub,
                                    h_nz_ub,
                                    h_l1,
                                    h_l0b,
                                    q_l1,
                                    k_l1,
                                    qk_l0a,
                                    kv_l0b,
                                    kv_l0b_t,
                                    lhs64_l0a,
                                    rhs64_l0b,
                                    vgated_l0a,
                                    a_l1,
                                    p_l1,
                                    attn_l1,
                                    vdiff_vn_l1,
                                    vgated_l1,
                                    tmp64_a_l0c,
                                    tmp64_b_l0c,
                                    mm128_a_l0c,
                                    mm128_b_l0c,
                                    dh_l0c,
                                    tril_le64_ub,
                                    eye_ub,
                                    v_in_ub,
                                    o_bf_ub,
                                    z_in_ub,
                                    g_ub,
                                    g_masked_ub,
                                    gcum_ub,
                                    beta_bf_ub,
                                    beta_f_ub,
                                    ep_ub,
                                    em_ub,
                                    eg_ub,
                                    dec_ub,
                                    kkt_p_ub,
                                    qk_a_ub,
                                    L_neg_ub,
                                    qh_ub,
                                    kh_vn_oi_ub,
                                    t1_ub,
                                    dh_ub,
                                    h_ub,
                                    bf64_tmp,
                                    bf64_tmp2,
                                    a_nz_ub,
                                    p_nz_ub,
                                    attn_nz_ub,
                                    nz128_a_ub,
                                    nz128_b_ub,
                                )

                        # Optional tail chunk (rem > 0): zero-copy in-bounds V/Z/O access
                        if rem > 0:
                            t0 = bos + nt_full * BT
                            last_idx = rem - 1
                            if save_ckpt:
                                if c_dst >= 0 and nt_full == c_chk:
                                    _store_h_to_ssm(
                                        c_dst, i_vh, SSM_out, h_ub, h_bf_ub, dh_ub
                                    )
                            T.copy(K[t0 : t0 + BT, i_kh * D : (i_kh + 1) * D], k_l1)
                            T.copy(Q[t0 : t0 + BT, i_kh * D : (i_kh + 1) * D], q_l1)
                            aiv_r0_in = sid * ROWS
                            aiv_valid_in = T.max(0, T.min(rem - aiv_r0_in, ROWS))
                            if aiv_valid_in > 0:
                                T.copy(
                                    MIXED_QKV[
                                        t0 + aiv_r0_in : t0 + aiv_r0_in + aiv_valid_in,
                                        V_OFF + i_vh * D : V_OFF + (i_vh + 1) * D,
                                    ],
                                    v_in_ub[0:aiv_valid_in, 0:D],
                                )
                            T.copy(G_T[i_vh, t0 : t0 + BT], g_ub)
                            T.copy(BETA_T[i_vh, t0 : t0 + BT], beta_bf_ub)
                            _chunk_body(
                                False,
                                sid,
                                i_vh,
                                t0,
                                rem,
                                last_idx,
                                O,
                                Z_SRC,
                                z_offset_s,
                                norm_eps_s,
                                nw_ub,
                                h_nz_ub,
                                h_l1,
                                h_l0b,
                                q_l1,
                                k_l1,
                                qk_l0a,
                                kv_l0b,
                                kv_l0b_t,
                                lhs64_l0a,
                                rhs64_l0b,
                                vgated_l0a,
                                a_l1,
                                p_l1,
                                attn_l1,
                                vdiff_vn_l1,
                                vgated_l1,
                                tmp64_a_l0c,
                                tmp64_b_l0c,
                                mm128_a_l0c,
                                mm128_b_l0c,
                                dh_l0c,
                                tril_le64_ub,
                                eye_ub,
                                v_in_ub,
                                o_bf_ub,
                                z_in_ub,
                                g_ub,
                                g_masked_ub,
                                gcum_ub,
                                beta_bf_ub,
                                beta_f_ub,
                                ep_ub,
                                em_ub,
                                eg_ub,
                                dec_ub,
                                kkt_p_ub,
                                qk_a_ub,
                                L_neg_ub,
                                qh_ub,
                                kh_vn_oi_ub,
                                t1_ub,
                                dh_ub,
                                h_ub,
                                bf64_tmp,
                                bf64_tmp2,
                                a_nz_ub,
                                p_nz_ub,
                                attn_nz_ub,
                                nz128_a_ub,
                                nz128_b_ub,
                            )

                        _store_h_to_ssm(slot, i_vh, SSM_out, h_ub, h_bf_ub, dh_ub)

    return tilelang.compile(tl_fused_gdn_prefill, target="ascend")


def can_run_fused_gdn_prefill_tilelang(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    norm_weight: Optional[torch.Tensor] = None,
    activation: str = "silu",
    z_source: Optional[torch.Tensor] = None,
    z_offset: int = 0,
) -> bool:
    """Return True if TileLang-Ascend fused_gdn_prefill supports the given tensors."""
    NK = int(num_k_heads)
    NV = int(num_v_heads)
    if NK <= 0 or NV <= 0 or NV % NK != 0:
        return False
    expected_qkv = (2 * NK + NV) * _D
    if (
        mixed_qkv.ndim != 2
        or mixed_qkv.dtype != torch.bfloat16
        or not mixed_qkv.is_contiguous()
        or mixed_qkv.shape[-1] < expected_qkv
    ):
        return False
    if not (
        a.is_contiguous()
        and b.is_contiguous()
        and A_log.is_contiguous()
        and dt_bias.is_contiguous()
        and ssm_states.is_contiguous()
        and cache_indices.is_contiguous()
        and cu_seqlens.is_contiguous()
    ):
        return False
    if (
        a.dtype not in DTYPE_TO_TL
        or b.dtype not in DTYPE_TO_TL
        or A_log.dtype not in DTYPE_TO_TL
        or dt_bias.dtype not in DTYPE_TO_TL
        or ssm_states.dtype not in DTYPE_TO_TL
    ):
        return False
    if ssm_states.ndim != 4 or ssm_states.shape[1:] != (NV, _D, _D):
        return False
    if cache_indices.dtype != torch.int32 or cu_seqlens.dtype != torch.int32:
        return False
    if norm_weight is not None:
        if (
            norm_weight.ndim != 1
            or norm_weight.shape[0] != _D
            or norm_weight.dtype not in DTYPE_TO_TL
            or not norm_weight.is_contiguous()
        ):
            return False
        try:
            normalize_activation(activation)
        except ValueError:
            return False
        z_src = z_source if z_source is not None else mixed_qkv
        z_off = int(z_offset) if z_source is not None else expected_qkv
        if (
            z_src.ndim != 2
            or z_src.dtype != torch.bfloat16
            or not z_src.is_contiguous()
            or z_src.shape[0] < mixed_qkv.shape[0]
            or z_off < 0
            or z_off + NV * _D > z_src.shape[-1]
        ):
            return False
    return True


def fused_gdn_prefill(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    chunk_indices: Optional[torch.Tensor],
    chunk_offsets: Optional[torch.Tensor],
    num_k_heads: int,
    num_v_heads: int,
    total_valid_tokens: Optional[int] = None,
    ckpt_chunk_idx: Optional[torch.Tensor] = None,
    ckpt_dst_slots: Optional[torch.Tensor] = None,
    norm_weight: Optional[torch.Tensor] = None,
    norm_eps: float = 1e-6,
    activation: str = "silu",
    z_source: Optional[torch.Tensor] = None,
    z_offset: int = 0,
) -> torch.Tensor:
    """Run Ascend 950 (arch35) pure-TileLang fused GDN prefill."""
    NK = int(num_k_heads)
    NV = int(num_v_heads)
    D = _D
    BT = _BT
    expected_qkv = (2 * NK + NV) * D
    if not can_run_fused_gdn_prefill_tilelang(
        mixed_qkv,
        a,
        b,
        A_log,
        dt_bias,
        ssm_states,
        cache_indices,
        cu_seqlens,
        NK,
        NV,
        norm_weight=norm_weight,
        activation=activation,
        z_source=z_source,
        z_offset=z_offset,
    ):
        raise ValueError(
            f"Unsupported inputs for TileLang fused_gdn_prefill: "
            f"mixed_qkv={tuple(mixed_qkv.shape)}/{mixed_qkv.dtype}, "
            f"ssm_states={tuple(ssm_states.shape)}/{ssm_states.dtype}, "
            f"NK={NK}, NV={NV}"
        )

    T_tot = int(mixed_qkv.shape[0])
    B = int(cu_seqlens.shape[0]) - 1
    dev = mixed_qkv.device
    if total_valid_tokens is None:
        total_valid_tokens = int(cu_seqlens[-1].item()) if B > 0 else 0
    if T_tot == 0 or B <= 0 or total_valid_tokens <= 0:
        return torch.zeros((T_tot, NV, D), dtype=mixed_qkv.dtype, device=dev)
    if chunk_indices is not None and chunk_indices.shape[0] == 0:
        return torch.zeros((T_tot, NV, D), dtype=mixed_qkv.dtype, device=dev)

    num_aic, num_aiv = get_npu_core_counts(device_index_of(mixed_qkv))
    in_cols = int(mixed_qkv.shape[-1])
    T_pad = T_tot + BT

    # Stage 0: Pure-TileLang 56-AIV Q/K L2Norm + Gating + vscatter transpose + trailing BT zero-pad
    q_norm = torch.empty((T_pad, NK * D), dtype=torch.bfloat16, device=dev)
    k_norm = torch.empty((T_pad, NK * D), dtype=torch.bfloat16, device=dev)
    g_T = torch.empty((NV, T_pad), dtype=torch.float32, device=dev)
    beta_T = torch.empty((NV, T_pad), dtype=torch.bfloat16, device=dev)

    s0_kernel = _compile_gdn_prefill_stage0(
        nk=NK,
        nv=NV,
        num_aiv=num_aiv,
        a_dtype=DTYPE_TO_TL[a.dtype],
        b_dtype=DTYPE_TO_TL[b.dtype],
        alog_dtype=DTYPE_TO_TL[A_log.dtype],
        dt_bias_dtype=DTYPE_TO_TL[dt_bias.dtype],
        in_cols=in_cols,
    )
    s0_kernel(
        mixed_qkv,
        a,
        b,
        A_log,
        dt_bias,
        q_norm,
        k_norm,
        g_T,
        beta_T,
        T_tot,
        T_pad,
    )

    # Stage 1+2 Fused: Algebraic WY Fusion + 8-panel 32x32 solve + T.Stage(0/1) prefetch
    save_ckpt = ckpt_chunk_idx is not None and ckpt_dst_slots is not None
    ckpt_idx_arg = ckpt_chunk_idx if save_ckpt else cache_indices
    ckpt_dst_arg = ckpt_dst_slots if save_ckpt else cache_indices

    apply_norm = norm_weight is not None
    if apply_norm:
        gate_act = normalize_activation(activation)
        z_src = z_source if z_source is not None else mixed_qkv
        z_off = int(z_offset) if z_source is not None else expected_qkv
        nw_arg = norm_weight
        nw_dtype = DTYPE_TO_TL[norm_weight.dtype]
    else:
        gate_act = "silu"
        z_src = mixed_qkv
        z_off = 0
        nw_arg = q_norm[0, :D]  # Unused dummy tensor of shape [D]
        nw_dtype = "bfloat16"

    tril_le, eye64 = _get_prefill_masks(mixed_qkv)
    out = torch.empty((T_tot, NV, D), dtype=torch.bfloat16, device=dev)

    fused_kernel = _compile_gdn_prefill_fused(
        nk=NK,
        nv=NV,
        num_aic=num_aic,
        in_cols=in_cols,
        ssm_dtype=DTYPE_TO_TL[ssm_states.dtype],
        save_ckpt=save_ckpt,
        apply_norm=apply_norm,
        norm_w_dtype=nw_dtype,
        gate_act=gate_act,
        z_cols=int(z_src.shape[-1]),
    )
    fused_kernel(
        q_norm,
        k_norm,
        mixed_qkv,
        g_T,
        beta_T,
        ssm_states,
        ssm_states,
        cache_indices,
        cu_seqlens,
        ckpt_idx_arg,
        ckpt_dst_arg,
        tril_le,
        eye64,
        z_src,
        nw_arg,
        out.view(T_tot, NV * D),
        B,
        z_off,
        float(norm_eps),
    )

    if T_tot > total_valid_tokens:
        out[total_valid_tokens:].zero_()
    return out
