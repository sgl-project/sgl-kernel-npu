"""Fused single-pass TileLang-Ascend Grouped Gemma RMSNorm for contiguous BF16 [R, G*D]."""

import math
from functools import lru_cache

import tilelang
import tilelang.ascend.language as T
import torch
from tilelang.ascend.language import simd as S

from ...utils.device_utils import device_index_of, get_npu_core_counts

_VL = 64
# Each AIV holds x_ub, w_ub, y_ub of length D in BF16 (6 * D bytes); cap at 16384 (~96 KB << 256 KB UB).
_MAX_TILELANG_GROUP_SIZE = 16384
_MAX_INT32 = 2**31 - 1


def can_run_grouped_gemma_rmsnorm(x, weight, group_size, eps) -> bool:
    """Fast metadata-only check for TileLang single-pass Grouped Gemma RMSNorm."""
    if not isinstance(x, torch.Tensor) or not isinstance(weight, torch.Tensor):
        return False
    if x.device.type != "npu" or weight.device != x.device:
        return False
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return False
    if not x.is_contiguous() or not weight.is_contiguous():
        return False
    if (
        type(group_size) is not int
        or group_size < _VL
        or group_size > _MAX_TILELANG_GROUP_SIZE
    ):
        return False
    if group_size % _VL != 0:
        return False
    if x.ndim != 2 or x.shape[1] <= 0 or x.shape[1] % group_size != 0:
        return False
    if weight.shape != (x.shape[1],):
        return False
    if x.numel() > _MAX_INT32:
        return False
    if type(eps) not in (int, float) or not math.isfinite(eps) or eps <= 0:
        return False
    return True


@lru_cache(None)
def _compile_grouped_gemma_rmsnorm(num_blocks: int, num_groups: int, group_size: int):
    VL = _VL
    G = num_groups
    D = group_size
    K = G * D
    D_PAIR = (D // (VL * 2)) * (VL * 2)
    INV_D = 1.0 / float(D)

    @T.prim_func
    def main(
        X: T.Tensor((T.dynamic("R"), K), "bfloat16"),
        W: T.Tensor((K,), "bfloat16"),
        Y: T.Tensor((T.dynamic("R"), K), "bfloat16"),
        R_s: T.int32,
        eps_s: T.float32,
    ):
        with T.Kernel(num_blocks) as bx:
            x_ub = T.alloc_shared((D,), "bfloat16")
            w_ub = T.alloc_shared((D,), "bfloat16")
            y_ub = T.alloc_shared((D,), "bfloat16")
            total_tasks = R_s * G
            num_iters = (total_tasks + num_blocks - 1) // num_blocks
            for it in T.serial(num_iters):
                t_id = bx + it * num_blocks
                if t_id < total_tasks:
                    row = t_id // G
                    head = t_id % G
                    T.copy(X[row, head * D : (head + 1) * D], x_ub)
                    T.copy(W[head * D : (head + 1) * D], w_ub)
                    with T.SimdVF():
                        m32 = S.pset(32, "PAT_ALL")
                        one_v = S.vdup(T.float32(1.0), "float32", m32)
                        acc = S.alloc_local((2,), "float32")
                        acc[0] = S.vdup(T.float32(0.0), "float32", m32)
                        acc[1] = S.vdup(T.float32(0.0), "float32", m32)
                        for c in range(0, D_PAIR, VL * 2):
                            x0 = S.vcvt(S.vld(x_ub[c], "UNPK_B16"), "float32", m32)
                            x1 = S.vcvt(S.vld(x_ub[c + VL], "UNPK_B16"), "float32", m32)
                            S.vmula(acc[0], x0, x0, m32)
                            S.vmula(acc[1], x1, x1, m32)
                        if D > D_PAIR:
                            xt = S.vcvt(S.vld(x_ub[D_PAIR], "UNPK_B16"), "float32", m32)
                            S.vmula(acc[0], xt, xt, m32)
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
    if (
        type(group_size) is not int
        or group_size < _VL
        or group_size > _MAX_TILELANG_GROUP_SIZE
        or group_size % _VL != 0
    ):
        raise ValueError(
            f"TileLang grouped_gemma_rmsnorm requires group_size to be a multiple of {_VL} in [{_VL}, {_MAX_TILELANG_GROUP_SIZE}]"
        )
    if x.ndim != 2 or x.shape[1] <= 0 or x.shape[1] % group_size != 0:
        raise ValueError(
            f"Expected 2D x[R, G*{group_size}] with positive width divisible by {group_size}"
        )
    width = x.shape[1]
    if weight.shape != (width,):
        raise ValueError(f"Expected weight[{width}]")
    if x.numel() > _MAX_INT32:
        raise ValueError(
            "TileLang grouped_gemma_rmsnorm input exceeds int32 indexing limit"
        )
    if type(eps) not in (int, float) or not math.isfinite(eps) or eps <= 0:
        raise ValueError("Expected finite positive epsilon")

    rows = x.shape[0]
    out = torch.empty_like(x)
    if rows == 0:
        return out
    num_groups = width // group_size
    _, num_aiv = get_npu_core_counts(device_index_of(x))
    kernel = _compile_grouped_gemma_rmsnorm(num_aiv, num_groups, group_size)
    kernel(x, weight, out, rows, float(eps))
    return out
