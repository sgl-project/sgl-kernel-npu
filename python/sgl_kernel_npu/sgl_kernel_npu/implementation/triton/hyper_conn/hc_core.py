"""HC mix (BF16 Cube projections) and combine (FP32 AIV gates, optional fused norm)."""

from functools import lru_cache

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@lru_cache(None)
def _vector_cores(device):
    # Cache immutable device metadata only, never tensor data or converted weights.
    properties = triton.runtime.driver.active.utils.get_device_properties(device)
    return max(1, int(properties["num_vectorcore"]))


def _grid(tensor, tasks):
    return (min(tasks, _vector_cores(tensor.device.index)),)


from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware


@triton.jit(do_not_specialize=["TOTAL"])
def _silu_quarter_bf16(X, Y, TOTAL, BLOCK: tl.constexpr):
    for start in range(tl.program_id(0) * BLOCK, TOTAL, tl.num_programs(0) * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < TOTAL
        x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32) * 0.25
        y = x * tl.sigmoid(x)
        tl.store(Y + offs, y.to(tl.bfloat16), mask=mask)


@triton.jit
def _mix(X, G, Y, ROWS: tl.constexpr, BLOCK: tl.constexpr):
    head = tl.arange(0, 4)
    for task in range(
        tl.program_id(0), ROWS * tl.cdiv(2560, BLOCK), tl.num_programs(0)
    ):
        row = (task // tl.cdiv(2560, BLOCK)).to(tl.int64)
        col = (task % tl.cdiv(2560, BLOCK)) * BLOCK + tl.arange(0, BLOCK)
        offset = row * 10240 + head[:, None] * 2560 + col[None, :]
        x = tl.load(X + offset, col[None, :] < 2560, other=0).to(tl.float32)
        logits = tl.load(G + offset, col[None, :] < 2560, other=0).to(tl.float32)
        y = tl.sum(x * tl.sigmoid(logits), 0) * 0.25
        tl.store(Y + row * 2560 + col, y, col < 2560)


@triton.jit(do_not_specialize=["ROWS"])
def _combine_gate_splitk(
    Normed, W, Part, ROWS, SPLITS: tl.constexpr, CHUNK: tl.constexpr
):
    offs = tl.arange(0, CHUNK)
    heads = tl.arange(0, 4)
    for task in range(tl.program_id(0), ROWS * SPLITS, tl.num_programs(0)):
        row = (task // SPLITS).to(tl.int64)
        sp = task % SPLITS
        k_offs = sp * CHUNK + offs
        m = k_offs < 10240
        n = tl.load(Normed + row * 10240 + k_offs, mask=m, other=0.0).to(tl.float32)
        w = tl.load(
            W + heads[:, None] * 10240 + k_offs[None, :], mask=m[None, :], other=0.0
        ).to(tl.float32)
        tl.store(Part + (row * SPLITS + sp) * 4 + heads, tl.sum(w * n[None, :], axis=1))


@triton.jit(do_not_specialize=["ROWS"])
def _combine_gate_full(Normed, W, Out, ROWS, BLOCK_K: tl.constexpr):
    offs = tl.arange(0, BLOCK_K)
    heads = tl.arange(0, 4)
    for r in range(tl.program_id(0), ROWS, tl.num_programs(0)):
        row = r.to(tl.int64)
        acc = tl.full((4, BLOCK_K), 0.0, tl.float32)
        for k in range(0, 10240, BLOCK_K):
            k_offs = k + offs
            m = k_offs < 10240
            n = tl.load(Normed + row * 10240 + k_offs, mask=m, other=0.0).to(tl.float32)
            w = tl.load(
                W + heads[:, None] * 10240 + k_offs[None, :], mask=m[None, :], other=0.0
            ).to(tl.float32)
            acc += w * n[None, :]
        tl.store(Out + row * 4 + heads, tl.sum(acc, axis=1))


@triton.jit
def _combine(B, R, G, Y, ROWS: tl.constexpr, BLOCK: tl.constexpr, SPLITS: tl.constexpr):
    head = tl.arange(0, 4)
    sp_offs = tl.arange(0, SPLITS)
    for task in range(
        tl.program_id(0), ROWS * tl.cdiv(2560, BLOCK), tl.num_programs(0)
    ):
        row = (task // tl.cdiv(2560, BLOCK)).to(tl.int64)
        col = (task % tl.cdiv(2560, BLOCK)) * BLOCK + tl.arange(0, BLOCK)
        if SPLITS == 1:
            logits = tl.load(G + row * 4 + head).to(tl.float32)
        else:
            logits = tl.sum(
                tl.load(G + (row * SPLITS + sp_offs[:, None]) * 4 + head[None, :]),
                axis=0,
            )
        gate = 2.0 * tl.sigmoid(logits * 0.25)
        block = tl.load(B + row * 2560 + col, col < 2560, other=0).to(tl.float32)
        offset = row * 10240 + head[:, None] * 2560 + col[None, :]
        residual = tl.load(R + offset, col[None, :] < 2560, other=0).to(tl.float32)
        y = tl.fma(block[None, :], gate[:, None], residual)
        tl.store(Y + offset, y, col[None, :] < 2560)


@triton.jit(do_not_specialize=["ROWS"])
def _combine_and_norm(
    B, R, G, NW, Y, YN, ROWS, SPLITS: tl.constexpr, EPS: tl.constexpr
):
    cols = tl.arange(0, 4096)
    mask = cols < 2560
    sp_offs = tl.arange(0, SPLITS)
    for task in range(tl.program_id(0), ROWS * 4, tl.num_programs(0)):
        row = (task // 4).to(tl.int64)
        head = task % 4
        if SPLITS == 1:
            logit = tl.load(G + row * 4 + head).to(tl.float32)
        else:
            logit = tl.sum(tl.load(G + (row * SPLITS + sp_offs) * 4 + head), axis=0)
        gate = 2.0 * tl.sigmoid(logit * 0.25)
        block = tl.load(B + row * 2560 + cols, mask=mask, other=0.0).to(tl.float32)
        offset = row * 10240 + head * 2560 + cols
        residual = tl.load(R + offset, mask=mask, other=0.0).to(tl.float32)
        # Retain BF16 rounding of the combined residual before next-layer norm.
        y_bf16 = tl.fma(block, gate, residual).to(tl.bfloat16)
        tl.store(Y + offset, y_bf16, mask=mask)
        yf = y_bf16.to(tl.float32)
        var = tl.sum(tl.where(mask, yf * yf, 0.0), axis=0) / 2560.0
        rstd = 1.0 / tl.sqrt(var + EPS)
        nw = tl.load(NW + head * 2560 + cols, mask=mask, other=0.0).to(tl.float32) + 1.0
        tl.store(YN + offset, (yf * rstd * nw).to(tl.bfloat16), mask=mask)


# Chunk rows to bound projection temporaries; the output still grows with R.
ROW_BLOCK = 4096
# With a preallocated full output, chunking begins to save combine scratch
# beyond two blocks. Use the same resource boundary for both operations.
DIRECT_ROWS = 2 * ROW_BLOCK


def _mix_project(x, down, up, out):
    hidden = F.linear(x, down)
    activated = torch.empty_like(hidden)
    total = hidden.numel()
    _silu_quarter_bf16[_grid(x, triton.cdiv(total, 1024))](
        hidden, activated, total, 1024, enable_fp_fusion=False
    )
    gates = F.linear(activated, up)
    _mix[_grid(x, x.shape[0] * 10)](
        x, gates, out, x.shape[0], 256, enable_fp_fusion=False
    )


def mix(x, down, up, hc, hs):
    # Native BF16 GEMMs accumulate in FP32 on Ascend Cube cores without casting
    # the [320, 10240] / [10240, 320] weights to FP32 on every invocation, and
    # still read live weights directly during graph replay.
    y = x.new_empty((x.shape[0], 2560))
    _mix_project(x, down, up, y)
    return y


def mix_chunked(x, down, up, hc, hs):
    out = x.new_empty((x.shape[0], hs))
    for start in range(0, x.shape[0], ROW_BLOCK):
        stop = min(start + ROW_BLOCK, x.shape[0])
        _mix_project(x[start:stop], down, up, out[start:stop])
    return out


def _combine_gates_fp32(normed, weight):
    rows = normed.shape[0]
    if rows <= 3:
        splits, chunk = 16, 1024
    elif rows <= 7:
        splits, chunk = 8, 2048
    elif rows <= 16:
        if get_hardware().generation == Generation.ARCH35:
            splits, chunk = 4, 4096
        else:
            splits, chunk = 8, 2048
    else:
        gates = torch.empty((rows, 4), dtype=torch.float32, device=normed.device)
        _combine_gate_full[_grid(normed, rows)](
            normed, weight, gates, rows, 2048, enable_fp_fusion=False
        )
        return gates, 1
    part = torch.empty((rows, splits, 4), dtype=torch.float32, device=normed.device)
    _combine_gate_splitk[_grid(normed, rows * splits)](
        normed, weight, part, rows, splits, chunk, enable_fp_fusion=False
    )
    return part, splits


def _combine_project(block, residual, normed, weight, out):
    gates, splits = _combine_gates_fp32(normed, weight)
    _combine[_grid(residual, residual.shape[0] * 5)](
        block,
        residual,
        gates,
        out,
        residual.shape[0],
        512,
        splits,
        enable_fp_fusion=False,
    )


def combine(block, residual, normed, weight, hc, hs):
    y = torch.empty_like(residual)
    _combine_project(block, residual, normed, weight, y)
    return y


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


def _combine_norm_project(
    block, residual, normed, weight, norm_weight, norm_eps, out, out_normed
):
    gates, splits = _combine_gates_fp32(normed, weight)
    rows = residual.shape[0]
    _combine_and_norm[_grid(residual, rows * 4)](
        block,
        residual,
        gates,
        norm_weight,
        out,
        out_normed,
        rows,
        splits,
        float(norm_eps),
        enable_fp_fusion=False,
    )


def combine_and_norm(block, residual, normed, weight, norm_weight, norm_eps, hc, hs):
    y = torch.empty_like(residual)
    y_normed = torch.empty_like(residual)
    _combine_norm_project(
        block, residual, normed, weight, norm_weight, norm_eps, y, y_normed
    )
    return y, y_normed


def combine_and_norm_chunked(
    block, residual, normed, weight, norm_weight, norm_eps, hc, hs
):
    out = torch.empty_like(residual)
    out_normed = torch.empty_like(residual)
    for start in range(0, residual.shape[0], ROW_BLOCK):
        stop = min(start + ROW_BLOCK, residual.shape[0])
        _combine_norm_project(
            block[start:stop],
            residual[start:stop],
            normed[start:stop],
            weight,
            norm_weight,
            norm_eps,
            out[start:stop],
            out_normed[start:stop],
        )
    return out, out_normed
