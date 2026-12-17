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


def grouped_gemma_rmsnorm(x, weight, group_size=None, eps=1e-6, out=None):
    if not isinstance(x, torch.Tensor) or not isinstance(weight, torch.Tensor):
        raise ValueError("Expected tensors")
    if x.device.type != "npu" or weight.device != x.device:
        raise ValueError("Expected tensors on the same NPU")
    if any(t.dtype != torch.bfloat16 or not t.is_contiguous() for t in (x, weight)):
        raise ValueError("Expected contiguous BF16 tensors")
    if x.ndim < 2 or weight.ndim != 1:
        raise ValueError("Expected >=2D x and 1D weight")
    if group_size is None:
        width = x.shape[-1]
    elif isinstance(group_size, bool) or not isinstance(group_size, int):
        raise ValueError("Expected positive integer group_size or None")
    else:
        width = group_size
    if width <= 0 or x.shape[-1] <= 0 or x.shape[-1] % width != 0:
        raise ValueError(
            f"Expected positive group_size dividing x.shape[-1], got x={tuple(x.shape)}, group_size={width}"
        )
    slices, remainder = divmod(weight.numel(), width)
    if remainder or slices <= 0 or (x.numel() // width) % slices != 0:
        raise ValueError(
            f"Expected weight length to be a positive multiple of {width} whose period divides group count"
        )
    if (
        isinstance(eps, bool)
        or not isinstance(eps, (int, float))
        or not math.isfinite(eps)
        or eps <= 0
    ):
        raise ValueError("Expected finite positive epsilon")

    out_buf = out if out is not None else torch.empty_like(x)
    if x.numel() == 0:
        return out_buf
    period_elems = slices * width
    flat_rows = x.numel() // period_elems
    x_2d = x.reshape(flat_rows, period_elems)
    out_2d = out_buf.reshape(flat_rows, period_elems)
    grid = (min(flat_rows * slices, _vector_cores(x.device.index)),)
    if width <= _MAX_SINGLE_PASS_BLOCK:
        block_n = max(16, triton.next_power_of_2(width))
        _grouped_gemma_rmsnorm_kernel[grid](
            x_2d,
            weight,
            out_2d,
            flat_rows,
            float(eps),
            slices,
            width,
            block_n,
            enable_fp_fusion=False,
        )
    else:
        _grouped_gemma_rmsnorm_tiled_kernel[grid](
            x_2d,
            weight,
            out_2d,
            flat_rows,
            float(eps),
            slices,
            width,
            _MAX_SINGLE_PASS_BLOCK,
            enable_fp_fusion=False,
        )
    return out_buf
