"""TileLang-Ascend BF16 HC4/H2560/L320 mix and combine kernels (zero Triton/BiShengIR).

- hc_combine / hc_combine_and_norm: single-kernel AIV SimdVF computing exact FP32
  dot(normed, weight) gates, gated residual combine, and optional next-layer
  Grouped Gemma RMSNorm without intermediate gate/part buffers.
- hc_mix:
  - R <= 32 (decode / MTP verify): fused Cube MixedKernel (down+silu_quarter and
    up+sigmoid_mix) avoiding intermediate [R, 10240] logits GM traffic.
  - R > 32 (prefill): CANN F.linear + TileLang AIV SimdVF silu_quarter and mix,
    chunked at 4096 rows above 8192 to bound projection scratch.
"""

from functools import lru_cache

import tilelang
import tilelang.ascend.language as T
import torch
import torch.nn.functional as F
from tilelang.ascend.language import simd as S

from ..utils import get_npu_core_counts

DIRECT_ROWS = 8192
CHUNK_ROWS = 4096


@lru_cache(None)
def _compile_combine(with_norm: bool, num_blocks: int):
    VL = 64
    D = 2560
    K = 10240
    BK = 2560
    INV_D = 1.0 / 2560.0

    @T.prim_func
    def main_plain(
        B: T.Tensor((T.dynamic("R"), D), "bfloat16"),
        Res: T.Tensor((T.dynamic("R"), K), "bfloat16"),
        Normed: T.Tensor((T.dynamic("R"), K), "bfloat16"),
        W: T.Tensor((4, K), "bfloat16"),
        Y: T.Tensor((T.dynamic("R"), K), "bfloat16"),
        R_s: T.int32,
    ):
        with T.Kernel(num_blocks) as bx:
            n_ub = T.alloc_shared((BK,), "bfloat16")
            w_ub = T.alloc_shared((BK,), "bfloat16")
            b_ub = T.alloc_shared((D,), "bfloat16")
            r_ub = T.alloc_shared((D,), "bfloat16")
            y_ub = T.alloc_shared((D,), "bfloat16")
            g_ub = T.alloc_shared((VL,), "float32")
            total_tasks = R_s * 4
            num_iters = (total_tasks + num_blocks - 1) // num_blocks
            for it in T.serial(num_iters):
                t_id = bx + it * num_blocks
                if t_id < total_tasks:
                    row = t_id // 4
                    head = t_id % 4
                    with T.SimdVF():
                        m32 = S.pset(32, "PAT_ALL")
                        S.vsts(
                            g_ub[0],
                            S.vdup(T.float32(0.0), "float32", m32),
                            m32,
                            "NORM_B32",
                        )
                    for ck in T.Pipelined(4, num_stages=2):
                        T.copy(Normed[row, ck * BK : (ck + 1) * BK], n_ub)
                        T.copy(W[head, ck * BK : (ck + 1) * BK], w_ub)
                        with T.SimdVF():
                            m32 = S.pset(32, "PAT_ALL")
                            acc = S.alloc_local((2,), "float32")
                            acc[0] = S.vld(g_ub[0], "NORM")
                            acc[1] = S.vdup(T.float32(0.0), "float32", m32)
                            for c in range(0, BK, VL * 2):
                                nv0 = S.vcvt(S.vld(n_ub[c], "UNPK_B16"), "float32", m32)
                                wv0 = S.vcvt(S.vld(w_ub[c], "UNPK_B16"), "float32", m32)
                                nv1 = S.vcvt(
                                    S.vld(n_ub[c + VL], "UNPK_B16"), "float32", m32
                                )
                                wv1 = S.vcvt(
                                    S.vld(w_ub[c + VL], "UNPK_B16"), "float32", m32
                                )
                                S.vmula(acc[0], nv0, wv0, m32)
                                S.vmula(acc[1], nv1, wv1, m32)
                            S.vsts(
                                g_ub[0],
                                S.vadd(acc[0], acc[1], m32),
                                m32,
                                "NORM_B32",
                            )
                    T.copy(B[row, 0:D], b_ub)
                    T.copy(Res[row, head * D : (head + 1) * D], r_ub)
                    with T.SimdVF():
                        m32 = S.pset(32, "PAT_ALL")
                        dot_v = S.vcadd(S.vld(g_ub[0], "NORM"), m32)
                        neg_q = S.vmuls(dot_v, T.float32(-0.25), m32)
                        one_v = S.vdup(T.float32(1.0), "float32", m32)
                        two_v = S.vdup(T.float32(2.0), "float32", m32)
                        gate_brc = S.vdupv(
                            S.vdiv(two_v, S.vadd(one_v, S.vexp(neg_q, m32), m32), m32),
                            m32,
                        )
                        for c in range(0, D, VL):
                            bv = S.vcvt(S.vld(b_ub[c], "UNPK_B16"), "float32", m32)
                            rv = S.vcvt(S.vld(r_ub[c], "UNPK_B16"), "float32", m32)
                            yv = S.vadd(S.vmul(bv, gate_brc, m32), rv, m32)
                            S.vsts(y_ub[c], S.vcvt(yv, "bfloat16", m32), m32, "PK_B32")
                    T.copy(y_ub, Y[row, head * D : (head + 1) * D])

    @T.prim_func
    def main_norm(
        B: T.Tensor((T.dynamic("R"), D), "bfloat16"),
        Res: T.Tensor((T.dynamic("R"), K), "bfloat16"),
        Normed: T.Tensor((T.dynamic("R"), K), "bfloat16"),
        W: T.Tensor((4, K), "bfloat16"),
        NW: T.Tensor((K,), "bfloat16"),
        Y: T.Tensor((T.dynamic("R"), K), "bfloat16"),
        YN: T.Tensor((T.dynamic("R"), K), "bfloat16"),
        R_s: T.int32,
        eps_s: T.float32,
    ):
        with T.Kernel(num_blocks) as bx:
            n_ub = T.alloc_shared((BK,), "bfloat16")
            w_ub = T.alloc_shared((BK,), "bfloat16")
            b_ub = T.alloc_shared((D,), "bfloat16")
            r_ub = T.alloc_shared((D,), "bfloat16")
            nw_ub = T.alloc_shared((D,), "bfloat16")
            y_ub = T.alloc_shared((D,), "bfloat16")
            yn_ub = T.alloc_shared((D,), "bfloat16")
            g_ub = T.alloc_shared((VL,), "float32")
            total_tasks = R_s * 4
            num_iters = (total_tasks + num_blocks - 1) // num_blocks
            for it in T.serial(num_iters):
                t_id = bx + it * num_blocks
                if t_id < total_tasks:
                    row = t_id // 4
                    head = t_id % 4
                    with T.SimdVF():
                        m32 = S.pset(32, "PAT_ALL")
                        S.vsts(
                            g_ub[0],
                            S.vdup(T.float32(0.0), "float32", m32),
                            m32,
                            "NORM_B32",
                        )
                    for ck in T.Pipelined(4, num_stages=2):
                        T.copy(Normed[row, ck * BK : (ck + 1) * BK], n_ub)
                        T.copy(W[head, ck * BK : (ck + 1) * BK], w_ub)
                        with T.SimdVF():
                            m32 = S.pset(32, "PAT_ALL")
                            acc = S.alloc_local((2,), "float32")
                            acc[0] = S.vld(g_ub[0], "NORM")
                            acc[1] = S.vdup(T.float32(0.0), "float32", m32)
                            for c in range(0, BK, VL * 2):
                                nv0 = S.vcvt(S.vld(n_ub[c], "UNPK_B16"), "float32", m32)
                                wv0 = S.vcvt(S.vld(w_ub[c], "UNPK_B16"), "float32", m32)
                                nv1 = S.vcvt(
                                    S.vld(n_ub[c + VL], "UNPK_B16"), "float32", m32
                                )
                                wv1 = S.vcvt(
                                    S.vld(w_ub[c + VL], "UNPK_B16"), "float32", m32
                                )
                                S.vmula(acc[0], nv0, wv0, m32)
                                S.vmula(acc[1], nv1, wv1, m32)
                            S.vsts(
                                g_ub[0],
                                S.vadd(acc[0], acc[1], m32),
                                m32,
                                "NORM_B32",
                            )
                    T.copy(B[row, 0:D], b_ub)
                    T.copy(Res[row, head * D : (head + 1) * D], r_ub)
                    T.copy(NW[head * D : (head + 1) * D], nw_ub)
                    with T.SimdVF():
                        m32 = S.pset(32, "PAT_ALL")
                        dot_v = S.vcadd(S.vld(g_ub[0], "NORM"), m32)
                        neg_q = S.vmuls(dot_v, T.float32(-0.25), m32)
                        one_v = S.vdup(T.float32(1.0), "float32", m32)
                        two_v = S.vdup(T.float32(2.0), "float32", m32)
                        gate_brc = S.vdupv(
                            S.vdiv(two_v, S.vadd(one_v, S.vexp(neg_q, m32), m32), m32),
                            m32,
                        )
                        sq_acc = S.alloc_local((2,), "float32")
                        sq_acc[0] = S.vdup(T.float32(0.0), "float32", m32)
                        sq_acc[1] = S.vdup(T.float32(0.0), "float32", m32)
                        for c in range(0, D, VL * 2):
                            bv0 = S.vcvt(S.vld(b_ub[c], "UNPK_B16"), "float32", m32)
                            rv0 = S.vcvt(S.vld(r_ub[c], "UNPK_B16"), "float32", m32)
                            yb0 = S.vcvt(
                                S.vadd(S.vmul(bv0, gate_brc, m32), rv0, m32),
                                "bfloat16",
                                m32,
                            )
                            S.vsts(y_ub[c], yb0, m32, "PK_B32")
                            bv1 = S.vcvt(
                                S.vld(b_ub[c + VL], "UNPK_B16"), "float32", m32
                            )
                            rv1 = S.vcvt(
                                S.vld(r_ub[c + VL], "UNPK_B16"), "float32", m32
                            )
                            yb1 = S.vcvt(
                                S.vadd(S.vmul(bv1, gate_brc, m32), rv1, m32),
                                "bfloat16",
                                m32,
                            )
                            S.vsts(y_ub[c + VL], yb1, m32, "PK_B32")
                        S.mem_bar("VST_VLD")
                        for c in range(0, D, VL * 2):
                            yf0 = S.vcvt(S.vld(y_ub[c], "UNPK_B16"), "float32", m32)
                            yf1 = S.vcvt(
                                S.vld(y_ub[c + VL], "UNPK_B16"), "float32", m32
                            )
                            S.vmula(sq_acc[0], yf0, yf0, m32)
                            S.vmula(sq_acc[1], yf1, yf1, m32)
                        sq = S.vcadd(S.vadd(sq_acc[0], sq_acc[1], m32), m32)
                        var_v = S.vadds(S.vmuls(sq, T.float32(INV_D), m32), eps_s, m32)
                        rstd_brc = S.vdupv(S.vdiv(one_v, S.vsqrt(var_v, m32), m32), m32)
                        for c in range(0, D, VL):
                            yf = S.vcvt(S.vld(y_ub[c], "UNPK_B16"), "float32", m32)
                            nwf = S.vadd(
                                S.vcvt(S.vld(nw_ub[c], "UNPK_B16"), "float32", m32),
                                one_v,
                                m32,
                            )
                            yn = S.vmul(S.vmul(yf, rstd_brc, m32), nwf, m32)
                            S.vsts(yn_ub[c], S.vcvt(yn, "bfloat16", m32), m32, "PK_B32")
                    T.copy(y_ub, Y[row, head * D : (head + 1) * D])
                    T.copy(yn_ub, YN[row, head * D : (head + 1) * D])

    return tilelang.compile(main_norm if with_norm else main_plain, target="ascend")


@lru_cache(None)
def _compile_down_silu_cube(
    BM: int, BN: int, BK: int, num_blocks: int, num_stages: int
):
    ROWS = BM // 2

    @T.prim_func
    def main(
        X: T.Tensor((T.dynamic("R"), 10240), "bfloat16"),
        Down: T.Tensor((320, 10240), "bfloat16"),
        Act: T.Tensor((T.dynamic("R"), 320), "bfloat16"),
        R_s: T.int32,
    ):
        with T.MixedKernel(num_blocks, sids=2) as (bx, sid):
            x_l1 = T.alloc_l1((BM, BK), "bfloat16")
            w_l1 = T.alloc_l1((BN, BK), "bfloat16")
            c_l0c = T.alloc_l0c((BM, BN), "float32")
            c_ub = T.alloc_shared((ROWS, BN), "float32")
            out_ub = T.alloc_shared((ROWS, BN), "bfloat16")
            n_tiles = 320 // BN
            m_tiles = (R_s + BM - 1) // BM
            total = m_tiles * n_tiles
            iters = (total + num_blocks - 1) // num_blocks
            for it in T.serial(iters):
                tid = bx + it * num_blocks
                if tid < total:
                    mt = tid // n_tiles
                    nt = tid % n_tiles
                    r0 = mt * BM
                    rem = T.min(BM, R_s - r0)
                    if rem == BM:
                        for kt in T.Pipelined(10240 // BK, num_stages=num_stages):
                            T.copy(X[r0 : r0 + BM, kt * BK : (kt + 1) * BK], x_l1)
                            T.copy(
                                Down[nt * BN : (nt + 1) * BN, kt * BK : (kt + 1) * BK],
                                w_l1,
                            )
                            T.gemm(
                                x_l1,
                                w_l1,
                                c_l0c,
                                transpose_B=True,
                                clear_accum=(kt == 0),
                            )
                    else:
                        for kt in T.Pipelined(10240 // BK, num_stages=num_stages):
                            T.copy(
                                X[r0 : r0 + rem, kt * BK : (kt + 1) * BK],
                                x_l1[0:rem, 0:BK],
                            )
                            T.copy(
                                Down[nt * BN : (nt + 1) * BN, kt * BK : (kt + 1) * BK],
                                w_l1,
                            )
                            T.gemm(
                                x_l1,
                                w_l1,
                                c_l0c,
                                transpose_B=True,
                                clear_accum=(kt == 0),
                            )
                    T.dual_copy(c_l0c, c_ub)
                    with T.SimdVF():
                        assert BN == 16, f"PAT_VL16 requires BN == 16, got {BN}"
                        m_bn = S.pset(32, "PAT_VL16")
                        one_v = S.vdup(T.float32(1.0), "float32", m_bn)
                        for r in range(ROWS):
                            h = S.vld(c_ub[r, 0], "NORM")
                            q = S.vmuls(h, T.float32(0.25), m_bn)
                            nq = S.vmuls(h, T.float32(-0.25), m_bn)
                            y = S.vdiv(q, S.vadd(one_v, S.vexp(nq, m_bn), m_bn), m_bn)
                            S.vsts(
                                out_ub[r, 0],
                                S.vcvt(y, "bfloat16", m_bn),
                                m_bn,
                                "PK_B32",
                            )
                    if rem == BM:
                        T.dual_copy(out_ub, Act[r0 : r0 + BM, nt * BN : (nt + 1) * BN])
                    else:
                        sub_r0 = r0 + sid * ROWS
                        sub_rem = T.max(0, T.min(ROWS, R_s - sub_r0))
                        if sub_rem > 0:
                            T.copy(
                                out_ub[0:sub_rem, 0:BN],
                                Act[sub_r0 : sub_r0 + sub_rem, nt * BN : (nt + 1) * BN],
                            )

    return tilelang.compile(main, target="ascend")


@lru_cache(None)
def _compile_up_mix_cube(BM: int, BN: int, num_blocks: int):
    ROWS = BM // 2
    D = 2560

    @T.prim_func
    def main(
        Act: T.Tensor((T.dynamic("R"), 320), "bfloat16"),
        Up: T.Tensor((10240, 320), "bfloat16"),
        X: T.Tensor((T.dynamic("R"), 10240), "bfloat16"),
        Out: T.Tensor((T.dynamic("R"), D), "bfloat16"),
        R_s: T.int32,
    ):
        with T.MixedKernel(num_blocks, sids=2) as (bx, sid):
            a_l1 = T.alloc_l1((BM, 320), "bfloat16")
            w_l1 = T.alloc_l1((BN, 320), "bfloat16")
            g_l0c = T.alloc_l0c((BM, BN), "float32")
            g_ub = T.alloc_shared((ROWS, BN), "float32")
            x_ub = T.alloc_shared((ROWS, BN), "bfloat16")
            acc_ub = T.alloc_shared((ROWS, BN), "float32")
            out_ub = T.alloc_shared((ROWS, BN), "bfloat16")
            n_tiles = D // BN
            m_tiles = (R_s + BM - 1) // BM
            total = m_tiles * n_tiles
            iters = (total + num_blocks - 1) // num_blocks
            for it in T.serial(iters):
                tid = bx + it * num_blocks
                if tid < total:
                    mt = tid // n_tiles
                    nt = tid % n_tiles
                    r0 = mt * BM
                    rem = T.min(BM, R_s - r0)
                    c0 = nt * BN
                    if rem == BM:
                        T.copy(Act[r0 : r0 + BM, 0:320], a_l1)
                    else:
                        T.copy(Act[r0 : r0 + rem, 0:320], a_l1[0:rem, 0:320])
                    with T.SimdVF():
                        m32 = S.pset(32, "PAT_ALL")
                        z = S.vdup(T.float32(0.0), "float32", m32)
                        for r in range(ROWS):
                            for c in range(0, BN, 64):
                                S.vsts(acc_ub[r, c], z, m32, "NORM_B32")
                    if rem == BM:
                        for h in T.Pipelined(4, num_stages=2):
                            T.copy(Up[h * D + c0 : h * D + c0 + BN, 0:320], w_l1)
                            T.gemm(
                                a_l1, w_l1, g_l0c, transpose_B=True, clear_accum=True
                            )
                            T.dual_copy(g_l0c, g_ub)
                            T.dual_copy(
                                X[r0 : r0 + BM, h * D + c0 : h * D + c0 + BN], x_ub
                            )
                            with T.SimdVF():
                                m32 = S.pset(32, "PAT_ALL")
                                one_v = S.vdup(T.float32(1.0), "float32", m32)
                                for r in range(ROWS):
                                    for c in range(0, BN, 64):
                                        gv = S.vld(g_ub[r, c], "NORM")
                                        sig = S.vdiv(
                                            one_v,
                                            S.vadd(
                                                one_v,
                                                S.vexp(
                                                    S.vmuls(gv, T.float32(-1.0), m32),
                                                    m32,
                                                ),
                                                m32,
                                            ),
                                            m32,
                                        )
                                        xv = S.vcvt(
                                            S.vld(x_ub[r, c], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                        av = S.vld(acc_ub[r, c], "NORM")
                                        S.vsts(
                                            acc_ub[r, c],
                                            S.vadd(av, S.vmul(xv, sig, m32), m32),
                                            m32,
                                            "NORM_B32",
                                        )
                    else:
                        sub_r0 = r0 + sid * ROWS
                        sub_rem = T.max(0, T.min(ROWS, R_s - sub_r0))
                        for h in T.Pipelined(4, num_stages=2):
                            T.copy(Up[h * D + c0 : h * D + c0 + BN, 0:320], w_l1)
                            T.gemm(
                                a_l1, w_l1, g_l0c, transpose_B=True, clear_accum=True
                            )
                            T.dual_copy(g_l0c, g_ub)
                            if sub_rem > 0:
                                T.copy(
                                    X[
                                        sub_r0 : sub_r0 + sub_rem,
                                        h * D + c0 : h * D + c0 + BN,
                                    ],
                                    x_ub[0:sub_rem, 0:BN],
                                )
                            with T.SimdVF():
                                m32 = S.pset(32, "PAT_ALL")
                                one_v = S.vdup(T.float32(1.0), "float32", m32)
                                for r in range(ROWS):
                                    for c in range(0, BN, 64):
                                        gv = S.vld(g_ub[r, c], "NORM")
                                        sig = S.vdiv(
                                            one_v,
                                            S.vadd(
                                                one_v,
                                                S.vexp(
                                                    S.vmuls(gv, T.float32(-1.0), m32),
                                                    m32,
                                                ),
                                                m32,
                                            ),
                                            m32,
                                        )
                                        xv = S.vcvt(
                                            S.vld(x_ub[r, c], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                        av = S.vld(acc_ub[r, c], "NORM")
                                        S.vsts(
                                            acc_ub[r, c],
                                            S.vadd(av, S.vmul(xv, sig, m32), m32),
                                            m32,
                                            "NORM_B32",
                                        )
                    with T.SimdVF():
                        m32 = S.pset(32, "PAT_ALL")
                        for r in range(ROWS):
                            for c in range(0, BN, 64):
                                yv = S.vmuls(
                                    S.vld(acc_ub[r, c], "NORM"),
                                    T.float32(0.25),
                                    m32,
                                )
                                S.vsts(
                                    out_ub[r, c],
                                    S.vcvt(yv, "bfloat16", m32),
                                    m32,
                                    "PK_B32",
                                )
                    if rem == BM:
                        T.dual_copy(out_ub, Out[r0 : r0 + BM, c0 : c0 + BN])
                    else:
                        sub_r0 = r0 + sid * ROWS
                        sub_rem = T.max(0, T.min(ROWS, R_s - sub_r0))
                        if sub_rem > 0:
                            T.copy(
                                out_ub[0:sub_rem, 0:BN],
                                Out[sub_r0 : sub_r0 + sub_rem, c0 : c0 + BN],
                            )

    return tilelang.compile(main, target="ascend")


@lru_cache(None)
def _compile_silu_quarter_aiv(num_blocks: int):
    VL = 64
    B = 2560  # 40 vectors

    @T.prim_func
    def main(
        X: T.Tensor((T.dynamic("N"),), "bfloat16"),
        Y: T.Tensor((T.dynamic("N"),), "bfloat16"),
        N_s: T.int32,
    ):
        with T.Kernel(num_blocks) as bx:
            x_ub = T.alloc_shared((B,), "bfloat16")
            y_ub = T.alloc_shared((B,), "bfloat16")
            n_tiles = (N_s + B - 1) // B
            iters = (n_tiles + num_blocks - 1) // num_blocks
            for it in T.serial(iters):
                tid = bx + it * num_blocks
                if tid < n_tiles:
                    off = tid * B
                    rem = T.min(B, N_s - off)
                    if rem == B:
                        T.copy(X[off : off + B], x_ub)
                    else:
                        T.copy(X[off : off + rem], x_ub[0:rem])
                    with T.SimdVF():
                        m32 = S.pset(32, "PAT_ALL")
                        one_v = S.vdup(T.float32(1.0), "float32", m32)
                        for c in range(0, B, VL):
                            h = S.vcvt(S.vld(x_ub[c], "UNPK_B16"), "float32", m32)
                            q = S.vmuls(h, T.float32(0.25), m32)
                            nq = S.vmuls(h, T.float32(-0.25), m32)
                            yv = S.vdiv(q, S.vadd(one_v, S.vexp(nq, m32), m32), m32)
                            S.vsts(y_ub[c], S.vcvt(yv, "bfloat16", m32), m32, "PK_B32")
                    if rem == B:
                        T.copy(y_ub, Y[off : off + B])
                    else:
                        T.copy(y_ub[0:rem], Y[off : off + rem])

    return tilelang.compile(main, target="ascend")


@lru_cache(None)
def _compile_mix_aiv(num_blocks: int):
    VL = 64
    D = 2560

    @T.prim_func
    def main(
        X: T.Tensor((T.dynamic("R"), 10240), "bfloat16"),
        G: T.Tensor((T.dynamic("R"), 10240), "bfloat16"),
        Y: T.Tensor((T.dynamic("R"), D), "bfloat16"),
        R_s: T.int32,
    ):
        with T.Kernel(num_blocks) as bx:
            x_ub = T.alloc_shared((D,), "bfloat16")
            g_ub = T.alloc_shared((D,), "bfloat16")
            acc_ub = T.alloc_shared((D,), "float32")
            y_ub = T.alloc_shared((D,), "bfloat16")
            iters = (R_s + num_blocks - 1) // num_blocks
            for it in T.serial(iters):
                row = bx + it * num_blocks
                if row < R_s:
                    with T.SimdVF():
                        m32 = S.pset(32, "PAT_ALL")
                        z = S.vdup(T.float32(0.0), "float32", m32)
                        for c in range(0, D, VL):
                            S.vsts(acc_ub[c], z, m32, "NORM_B32")
                    for h in T.Pipelined(4, num_stages=2):
                        T.copy(X[row, h * D : (h + 1) * D], x_ub)
                        T.copy(G[row, h * D : (h + 1) * D], g_ub)
                        with T.SimdVF():
                            m32 = S.pset(32, "PAT_ALL")
                            one_v = S.vdup(T.float32(1.0), "float32", m32)
                            for c in range(0, D, VL):
                                xv = S.vcvt(S.vld(x_ub[c], "UNPK_B16"), "float32", m32)
                                gv = S.vcvt(S.vld(g_ub[c], "UNPK_B16"), "float32", m32)
                                sig = S.vdiv(
                                    one_v,
                                    S.vadd(
                                        one_v,
                                        S.vexp(S.vmuls(gv, T.float32(-1.0), m32), m32),
                                        m32,
                                    ),
                                    m32,
                                )
                                av = S.vld(acc_ub[c], "NORM")
                                S.vsts(
                                    acc_ub[c],
                                    S.vadd(av, S.vmul(xv, sig, m32), m32),
                                    m32,
                                    "NORM_B32",
                                )
                    with T.SimdVF():
                        m32 = S.pset(32, "PAT_ALL")
                        for c in range(0, D, VL):
                            yv = S.vmuls(S.vld(acc_ub[c], "NORM"), T.float32(0.25), m32)
                            S.vsts(y_ub[c], S.vcvt(yv, "bfloat16", m32), m32, "PK_B32")
                    T.copy(y_ub, Y[row, 0:D])

    return tilelang.compile(main, target="ascend")


def mix(x, down, up, hc, hs):
    rows = x.shape[0]
    num_aic, num_aiv = get_npu_core_counts(x.device.index or 0)
    if rows <= 16:
        act = torch.empty((rows, 320), dtype=x.dtype, device=x.device)
        out = torch.empty((rows, hs), dtype=x.dtype, device=x.device)
        kd = _compile_down_silu_cube(16, 16, 1024, min(20, num_aic), 3)
        ku = _compile_up_mix_cube(16, 64, num_aic)
        kd(x, down, act, rows)
        ku(act, up, x, out, rows)
        return out
    if rows <= 32:
        act = torch.empty((rows, 320), dtype=x.dtype, device=x.device)
        out = torch.empty((rows, hs), dtype=x.dtype, device=x.device)
        kd = _compile_down_silu_cube(32, 16, 1024, min(20, num_aic), 2)
        ku = _compile_up_mix_cube(32, 64, num_aic)
        kd(x, down, act, rows)
        ku(act, up, x, out, rows)
        return out
    if rows <= DIRECT_ROWS:
        return _mix_large(x, down, up, hs, num_aiv)
    out = x.new_empty((rows, hs))
    for start in range(0, rows, CHUNK_ROWS):
        end = min(start + CHUNK_ROWS, rows)
        out[start:end].copy_(_mix_large(x[start:end], down, up, hs, num_aiv))
    return out


def _mix_large(x, down, up, hs, num_aiv):
    rows = x.shape[0]
    proj = F.linear(x, down)
    act = torch.empty_like(proj)
    k_silu = _compile_silu_quarter_aiv(num_aiv)
    k_silu(proj.view(-1), act.view(-1), proj.numel())
    gates = F.linear(act, up)
    out = torch.empty((rows, hs), dtype=x.dtype, device=x.device)
    k_mix = _compile_mix_aiv(num_aiv)
    k_mix(x, gates, out, rows)
    return out


def combine(block, residual, normed, weight, hc, hs):
    rows = residual.shape[0]
    _, num_aiv = get_npu_core_counts(residual.device.index or 0)
    out = torch.empty_like(residual)
    kernel = _compile_combine(False, num_aiv)
    kernel(block, residual, normed, weight, out, rows)
    return out


def combine_and_norm(block, residual, normed, weight, norm_weight, norm_eps, hc, hs):
    rows = residual.shape[0]
    _, num_aiv = get_npu_core_counts(residual.device.index or 0)
    out = torch.empty_like(residual)
    out_norm = torch.empty_like(residual)
    kernel = _compile_combine(True, num_aiv)
    kernel(
        block,
        residual,
        normed,
        weight,
        norm_weight,
        out,
        out_norm,
        rows,
        float(norm_eps),
    )
    return out, out_norm
