"""Fused single-pass TileLang-Ascend Grouped Gemma RMSNorm for BF16 [R, 10240] (4x2560)."""

import math
from functools import lru_cache

import tilelang
import tilelang.ascend.language as T
import torch
from tilelang.ascend.language import simd as S

from ..utils import get_npu_core_counts


@lru_cache(None)
def _compile_grouped_gemma_rmsnorm(num_blocks: int):
    VL = 64
    D = 2560
    INV_D = 1.0 / 2560.0

    @T.prim_func
    def main(
        X: T.Tensor((T.dynamic("R"), 10240), "bfloat16"),
        W: T.Tensor((10240,), "bfloat16"),
        Y: T.Tensor((T.dynamic("R"), 10240), "bfloat16"),
        R_s: T.int32,
        eps_s: T.float32,
    ):
        with T.Kernel(num_blocks) as bx:
            x_ub = T.alloc_shared((D,), "bfloat16")
            w_ub = T.alloc_shared((D,), "bfloat16")
            y_ub = T.alloc_shared((D,), "bfloat16")
            total_tasks = R_s * 4
            num_iters = (total_tasks + num_blocks - 1) // num_blocks
            for it in T.serial(num_iters):
                t_id = bx + it * num_blocks
                if t_id < total_tasks:
                    row = t_id // 4
                    head = t_id % 4
                    T.copy(X[row, head * D : (head + 1) * D], x_ub)
                    T.copy(W[head * D : (head + 1) * D], w_ub)
                    with T.SimdVF():
                        m32 = S.pset(32, "PAT_ALL")
                        one_v = S.vdup(T.float32(1.0), "float32", m32)
                        acc = S.alloc_local((2,), "float32")
                        acc[0] = S.vdup(T.float32(0.0), "float32", m32)
                        acc[1] = S.vdup(T.float32(0.0), "float32", m32)
                        for c in range(0, D, VL * 2):
                            x0 = S.vcvt(S.vld(x_ub[c], "UNPK_B16"), "float32", m32)
                            x1 = S.vcvt(S.vld(x_ub[c + VL], "UNPK_B16"), "float32", m32)
                            S.vmula(acc[0], x0, x0, m32)
                            S.vmula(acc[1], x1, x1, m32)
                        sq = S.vcadd(S.vadd(acc[0], acc[1], m32), m32)
                        var_v = S.vadds(S.vmuls(sq, T.float32(INV_D), m32), eps_s, m32)
                        rstd_brc = S.vdupv(S.vdiv(one_v, S.vsqrt(var_v, m32), m32), m32)
                        for c in range(0, D, VL):
                            xv = S.vcvt(S.vld(x_ub[c], "UNPK_B16"), "float32", m32)
                            wv = S.vadd(
                                S.vcvt(S.vld(w_ub[c], "UNPK_B16"), "float32", m32),
                                one_v,
                                m32,
                            )
                            yv = S.vmul(S.vmul(xv, rstd_brc, m32), wv, m32)
                            S.vsts(y_ub[c], S.vcvt(yv, "bfloat16", m32), m32, "PK_B32")
                    T.copy(y_ub, Y[row, head * D : (head + 1) * D])

    return tilelang.compile(main, target="ascend")


def grouped_gemma_rmsnorm(x, weight, group_size, eps):
    if not isinstance(x, torch.Tensor) or not isinstance(weight, torch.Tensor):
        raise ValueError("Expected tensors")
    if x.device.type != "npu" or weight.device != x.device:
        raise ValueError("Expected tensors on the same NPU")
    if any(t.dtype != torch.bfloat16 or not t.is_contiguous() for t in (x, weight)):
        raise ValueError("Expected contiguous BF16 tensors")
    if x.ndim != 2 or x.shape[1] != 10240 or weight.shape != (10240,):
        raise ValueError("Expected x[R,10240], weight[10240]")
    if type(group_size) is not int or group_size != 2560:
        raise ValueError("Expected group_size=2560")
    if type(eps) not in (int, float) or not math.isfinite(eps) or eps <= 0:
        raise ValueError("Expected finite positive epsilon")

    rows = x.shape[0]
    out = torch.empty_like(x)
    if rows == 0:
        return out
    _, num_aiv = get_npu_core_counts(x.device.index or 0)
    kernel = _compile_grouped_gemma_rmsnorm(num_aiv)
    kernel(x, weight, out, rows, float(eps))
    return out
