"""Fused Triton Grouped Gemma RMSNorm for arbitrary contiguous BF16 [R, G*D]."""

import math
from functools import lru_cache

import torch
import triton
import triton.language as tl

_MAX_SINGLE_PASS_BLOCK = 4096


@lru_cache(None)
def _vector_cores(device):
    properties = triton.runtime.driver.active.utils.get_device_properties(device)
    return max(1, int(properties["num_vectorcore"]))


@triton.jit(do_not_specialize=["ROWS"])
def _grouped_gemma_rmsnorm_kernel(
    X,
    W,
    Y,
    ROWS,
    EPS: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    cols = tl.arange(0, BLOCK_N)
    mask = cols < D
    for task in range(tl.program_id(0), ROWS * G, tl.num_programs(0)):
        row = (task // G).to(tl.int64)
        head = task % G
        off = row * (G * D) + head * D + cols
        x = tl.load(X + off, mask=mask, other=0.0).to(tl.float32)
        var = tl.sum(tl.where(mask, x * x, 0.0), axis=0) / D
        rstd = 1.0 / tl.sqrt(var + EPS)
        # Read BF16 weights live and add 1.0 in register so graph replay observes
        # weight updates without per-call Cast/Adds kernel launches or rstd writes.
        w = tl.load(W + head * D + cols, mask=mask, other=0.0).to(tl.float32) + 1.0
        tl.store(Y + off, (x * rstd * w).to(tl.bfloat16), mask=mask)


@triton.jit(do_not_specialize=["ROWS"])
def _grouped_gemma_rmsnorm_tiled_kernel(
    X,
    W,
    Y,
    ROWS,
    EPS: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_N)
    for task in range(tl.program_id(0), ROWS * G, tl.num_programs(0)):
        row = (task // G).to(tl.int64)
        head = task % G
        base_x = row * (G * D) + head * D
        base_w = head * D
        sq_sum = tl.full((), 0.0, tl.float32)
        for c0 in range(0, D, BLOCK_N):
            cols = c0 + offs
            mask = cols < D
            x = tl.load(X + base_x + cols, mask=mask, other=0.0).to(tl.float32)
            sq_sum += tl.sum(tl.where(mask, x * x, 0.0), axis=0)
        rstd = 1.0 / tl.sqrt(sq_sum / D + EPS)
        for c0 in range(0, D, BLOCK_N):
            cols = c0 + offs
            mask = cols < D
            x = tl.load(X + base_x + cols, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(W + base_w + cols, mask=mask, other=0.0).to(tl.float32) + 1.0
            tl.store(Y + base_x + cols, (x * rstd * w).to(tl.bfloat16), mask=mask)


def grouped_gemma_rmsnorm(x, weight, group_size, eps):
    if not isinstance(x, torch.Tensor) or not isinstance(weight, torch.Tensor):
        raise ValueError("Expected tensors")
    if x.device.type != "npu" or weight.device != x.device:
        raise ValueError("Expected tensors on the same NPU")
    if any(t.dtype != torch.bfloat16 or not t.is_contiguous() for t in (x, weight)):
        raise ValueError("Expected contiguous BF16 tensors")
    if type(group_size) is not int or group_size <= 0:
        raise ValueError("Expected positive integer group_size")
    if x.ndim != 2 or x.shape[1] <= 0 or x.shape[1] % group_size != 0:
        raise ValueError(
            f"Expected 2D x[R, G*{group_size}] with positive width divisible by {group_size}"
        )
    width = x.shape[1]
    if weight.shape != (width,):
        raise ValueError(f"Expected weight[{width}]")
    if type(eps) not in (int, float) or not math.isfinite(eps) or eps <= 0:
        raise ValueError("Expected finite positive epsilon")

    rows = x.shape[0]
    out = torch.empty_like(x)
    if rows == 0:
        return out
    num_groups = width // group_size
    grid = (min(rows * num_groups, _vector_cores(x.device.index)),)
    if group_size <= _MAX_SINGLE_PASS_BLOCK:
        block_n = max(16, triton.next_power_of_2(group_size))
        _grouped_gemma_rmsnorm_kernel[grid](
            x,
            weight,
            out,
            rows,
            float(eps),
            num_groups,
            group_size,
            block_n,
            enable_fp_fusion=False,
        )
    else:
        _grouped_gemma_rmsnorm_tiled_kernel[grid](
            x,
            weight,
            out,
            rows,
            float(eps),
            num_groups,
            group_size,
            _MAX_SINGLE_PASS_BLOCK,
            enable_fp_fusion=False,
        )
    return out
