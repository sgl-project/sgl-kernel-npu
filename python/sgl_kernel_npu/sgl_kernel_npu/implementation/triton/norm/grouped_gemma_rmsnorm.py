"""Fused single-pass Triton Grouped Gemma RMSNorm for BF16 [R, 10240] (4x2560)."""

import math
from functools import lru_cache

import torch
import triton
import triton.language as tl


@lru_cache(None)
def _vector_cores(device):
    properties = triton.runtime.driver.active.utils.get_device_properties(device)
    return max(1, int(properties["num_vectorcore"]))


@triton.jit(do_not_specialize=["ROWS"])
def _grouped_gemma_rmsnorm_kernel(X, W, Y, ROWS, EPS: tl.constexpr):
    cols = tl.arange(0, 4096)
    mask = cols < 2560
    for task in range(tl.program_id(0), ROWS * 4, tl.num_programs(0)):
        row = (task // 4).to(tl.int64)
        head = task % 4
        off = row * 10240 + head * 2560 + cols
        x = tl.load(X + off, mask=mask, other=0.0).to(tl.float32)
        var = tl.sum(tl.where(mask, x * x, 0.0), axis=0) / 2560.0
        rstd = 1.0 / tl.sqrt(var + EPS)
        # Read BF16 weights live and add 1.0 in register so graph replay observes
        # weight updates without per-call Cast/Adds kernel launches or rstd writes.
        w = tl.load(W + head * 2560 + cols, mask=mask, other=0.0).to(tl.float32) + 1.0
        tl.store(Y + off, (x * rstd * w).to(tl.bfloat16), mask=mask)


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
    grid = (min(rows * 4, _vector_cores(x.device.index)),)
    _grouped_gemma_rmsnorm_kernel[grid](
        x, weight, out, rows, float(eps), enable_fp_fusion=False
    )
    return out
