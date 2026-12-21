"""HC mix/combine with FP32 projections and Triton gates."""

from functools import lru_cache

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from ..activation.fused_sigmoid_mul import fused_sigmoid_mul


@lru_cache(None)
def _vector_cores(device):
    # Cache immutable device metadata only, never tensor data or converted weights.
    properties = triton.runtime.driver.active.utils.get_device_properties(device)
    return max(1, int(properties["num_vectorcore"]))


def _grid(tensor, tasks):
    return (min(tasks, _vector_cores(tensor.device.index)),)


@triton.jit(do_not_specialize=["ROWS"])
def _mix(X, G, Y, ROWS, HS: tl.constexpr, BLOCK: tl.constexpr):
    head = tl.arange(0, 4)
    for task in range(tl.program_id(0), ROWS * tl.cdiv(HS, BLOCK), tl.num_programs(0)):
        row = (task // tl.cdiv(HS, BLOCK)).to(tl.int64)
        col = (task % tl.cdiv(HS, BLOCK)) * BLOCK + tl.arange(0, BLOCK)
        offset = row * (4 * HS) + head[:, None] * HS + col[None, :]
        x = tl.load(X + offset, col[None, :] < HS, other=0).to(tl.float32)
        logits = tl.load(G + offset, col[None, :] < HS, other=0)
        y = tl.sum(x * tl.sigmoid(logits), 0) * 0.25
        tl.store(Y + row * HS + col, y, col < HS)


@triton.jit(do_not_specialize=["ROWS"])
def _combine(B, R, G, Y, ROWS, HS: tl.constexpr, BLOCK: tl.constexpr):
    head = tl.arange(0, 4)
    for task in range(tl.program_id(0), ROWS * tl.cdiv(HS, BLOCK), tl.num_programs(0)):
        row = (task // tl.cdiv(HS, BLOCK)).to(tl.int64)
        col = (task % tl.cdiv(HS, BLOCK)) * BLOCK + tl.arange(0, BLOCK)
        logits = tl.load(G + row * 4 + head)
        gate = 2.0 * tl.sigmoid(logits * 0.25)
        block = tl.load(B + row * HS + col, col < HS, other=0).to(tl.float32)
        offset = row * (4 * HS) + head[:, None] * HS + col[None, :]
        residual = tl.load(R + offset, col[None, :] < HS, other=0).to(tl.float32)
        y = tl.fma(block[None, :], gate[:, None], residual)
        tl.store(Y + offset, y, col[None, :] < HS)


# Chunk rows to bound FP32 projection temporaries; the output still grows with R.
ROW_BLOCK = 4096
# With a preallocated full output, chunking begins to save combine scratch
# beyond two blocks. Use the same resource boundary for both operations.
DIRECT_ROWS = 2 * ROW_BLOCK


def _mix_project(x, down, up32, out):
    hidden = torch.mm(x, down.T, out_dtype=torch.float32)
    scaled = hidden * 0.25
    activated = fused_sigmoid_mul(scaled, scaled)
    gates = F.linear(activated, up32)
    rows, hs = out.shape
    tile = 256
    _mix[_grid(x, rows * triton.cdiv(hs, tile))](
        x, gates, out, rows, hs, tile, enable_fp_fusion=False
    )


def mix(x, down, up, hc, hs):
    out = x.new_empty((x.shape[0], hs))
    _mix_project(x, down, up.float(), out)
    return out


def mix_chunked(x, down, up, hc, hs):
    out = x.new_empty((x.shape[0], hs))
    up32 = up.float()
    for start in range(0, x.shape[0], ROW_BLOCK):
        stop = min(start + ROW_BLOCK, x.shape[0])
        _mix_project(x[start:stop], down, up32, out[start:stop])
    return out


def _combine_project(block, residual, normed, weight, out):
    gates = torch.mm(normed, weight.T, out_dtype=torch.float32)
    rows, hs = block.shape
    tile = 512
    _combine[_grid(residual, rows * triton.cdiv(hs, tile))](
        block, residual, gates, out, rows, hs, tile, enable_fp_fusion=False
    )


def combine(block, residual, normed, weight, hc, hs):
    out = torch.empty_like(residual)
    _combine_project(block, residual, normed, weight, out)
    return out


def combine_chunked(block, residual, normed, weight, hc, hs):
    out = torch.empty_like(residual)
    for start in range(0, residual.shape[0], ROW_BLOCK):
        stop = min(start + ROW_BLOCK, residual.shape[0])
        _combine_project(
            block[start:stop],
            residual[start:stop],
            normed[start:stop],
            weight,
            out[start:stop],
        )
    return out
