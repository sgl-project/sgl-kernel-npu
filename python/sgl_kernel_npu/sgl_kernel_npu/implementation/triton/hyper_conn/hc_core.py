"""General HC mix (BF16 Cube projections) and combine (FP32 AIV gates, optional fused norm)."""

from functools import lru_cache

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware

_MAX_SINGLE_PASS_NORM = 4096


@lru_cache(None)
def _vector_cores(device):
    # Cache immutable device metadata only, never tensor data or converted weights.
    properties = triton.runtime.driver.active.utils.get_device_properties(device)
    return max(1, int(properties["num_vectorcore"]))


def _grid(tensor, tasks):
    return (min(tasks, _vector_cores(tensor.device.index)),)


@triton.jit(do_not_specialize=["TOTAL"])
def _silu_scaled_bf16(X, Y, TOTAL, INV_HC: tl.constexpr, BLOCK: tl.constexpr):
    for start in range(tl.program_id(0) * BLOCK, TOTAL, tl.num_programs(0) * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < TOTAL
        x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32) * INV_HC
        y = x * tl.sigmoid(x)
        tl.store(Y + offs, y.to(tl.bfloat16), mask=mask)


@triton.jit(do_not_specialize=["ROWS"])
def _mix(
    X,
    G,
    Y,
    ROWS,
    BLOCK: tl.constexpr,
    HC: tl.constexpr,
    HC_PAD: tl.constexpr,
    D: tl.constexpr,
):
    head = tl.arange(0, HC_PAD)
    h_mask = head < HC
    inv_hc: tl.constexpr = 1.0 / HC
    num_blocks: tl.constexpr = tl.cdiv(D, BLOCK)
    for task in range(tl.program_id(0), ROWS * num_blocks, tl.num_programs(0)):
        row = (task // num_blocks).to(tl.int64)
        col = (task % num_blocks) * BLOCK + tl.arange(0, BLOCK)
        mask = h_mask[:, None] & (col[None, :] < D)
        offset = row * (HC * D) + head[:, None] * D + col[None, :]
        x = tl.load(X + offset, mask, other=0.0).to(tl.float32)
        logits = tl.load(G + offset, mask, other=0.0).to(tl.float32)
        y = tl.sum(tl.where(mask, x * tl.sigmoid(logits), 0.0), 0) * inv_hc
        tl.store(Y + row * D + col, y, col < D)


@triton.jit(do_not_specialize=["ROWS"])
def _combine_gate_splitk(
    Normed,
    W,
    Part,
    ROWS,
    SPLITS: tl.constexpr,
    CHUNK: tl.constexpr,
    HC: tl.constexpr,
    HC_PAD: tl.constexpr,
    K: tl.constexpr,
):
    offs = tl.arange(0, CHUNK)
    heads = tl.arange(0, HC_PAD)
    h_mask = heads < HC
    for task in range(tl.program_id(0), ROWS * SPLITS, tl.num_programs(0)):
        row = (task // SPLITS).to(tl.int64)
        sp = task % SPLITS
        k_offs = sp * CHUNK + offs
        m = k_offs < K
        n = tl.load(Normed + row * K + k_offs, mask=m, other=0.0).to(tl.float32)
        w = tl.load(
            W + heads[:, None] * K + k_offs[None, :],
            mask=h_mask[:, None] & m[None, :],
            other=0.0,
        ).to(tl.float32)
        tl.store(
            Part + (row * SPLITS + sp) * HC + heads,
            tl.sum(w * n[None, :], axis=1),
            mask=h_mask,
        )


@triton.jit(do_not_specialize=["ROWS"])
def _combine_gate_full(
    Normed,
    W,
    Out,
    ROWS,
    BLOCK_K: tl.constexpr,
    HC: tl.constexpr,
    HC_PAD: tl.constexpr,
    K: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_K)
    heads = tl.arange(0, HC_PAD)
    h_mask = heads < HC
    for r in range(tl.program_id(0), ROWS, tl.num_programs(0)):
        row = r.to(tl.int64)
        acc = tl.full((HC_PAD, BLOCK_K), 0.0, tl.float32)
        for k in range(0, K, BLOCK_K):
            k_offs = k + offs
            m = k_offs < K
            n = tl.load(Normed + row * K + k_offs, mask=m, other=0.0).to(tl.float32)
            w = tl.load(
                W + heads[:, None] * K + k_offs[None, :],
                mask=h_mask[:, None] & m[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += w * n[None, :]
        tl.store(Out + row * HC + heads, tl.sum(acc, axis=1), mask=h_mask)


@triton.jit(do_not_specialize=["ROWS"])
def _combine(
    B,
    R,
    G,
    Y,
    ROWS,
    BLOCK: tl.constexpr,
    SPLITS: tl.constexpr,
    HC: tl.constexpr,
    HC_PAD: tl.constexpr,
    D: tl.constexpr,
):
    head = tl.arange(0, HC_PAD)
    h_mask = head < HC
    sp_offs = tl.arange(0, SPLITS)
    inv_hc: tl.constexpr = 1.0 / HC
    num_blocks: tl.constexpr = tl.cdiv(D, BLOCK)
    for task in range(tl.program_id(0), ROWS * num_blocks, tl.num_programs(0)):
        row = (task // num_blocks).to(tl.int64)
        col = (task % num_blocks) * BLOCK + tl.arange(0, BLOCK)
        if SPLITS == 1:
            logits = tl.load(G + row * HC + head, mask=h_mask, other=0.0).to(tl.float32)
        else:
            logits = tl.sum(
                tl.load(
                    G + (row * SPLITS + sp_offs[:, None]) * HC + head[None, :],
                    mask=h_mask[None, :],
                    other=0.0,
                ),
                axis=0,
            )
        gate = 2.0 * tl.sigmoid(logits * inv_hc)
        block = tl.load(B + row * D + col, col < D, other=0.0).to(tl.float32)
        mask = h_mask[:, None] & (col[None, :] < D)
        offset = row * (HC * D) + head[:, None] * D + col[None, :]
        residual = tl.load(R + offset, mask, other=0.0).to(tl.float32)
        y = tl.fma(block[None, :], gate[:, None], residual)
        tl.store(Y + offset, y, mask)


@triton.jit(do_not_specialize=["ROWS"])
def _combine_and_norm(
    B,
    R,
    G,
    NW,
    Y,
    YN,
    ROWS,
    SPLITS: tl.constexpr,
    EPS: tl.constexpr,
    HC: tl.constexpr,
    D: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    cols = tl.arange(0, BLOCK_N)
    mask = cols < D
    sp_offs = tl.arange(0, SPLITS)
    inv_hc: tl.constexpr = 1.0 / HC
    for task in range(tl.program_id(0), ROWS * HC, tl.num_programs(0)):
        row = (task // HC).to(tl.int64)
        head = task % HC
        if SPLITS == 1:
            logit = tl.load(G + row * HC + head).to(tl.float32)
        else:
            logit = tl.sum(tl.load(G + (row * SPLITS + sp_offs) * HC + head), axis=0)
        gate = 2.0 * tl.sigmoid(logit * inv_hc)
        block = tl.load(B + row * D + cols, mask=mask, other=0.0).to(tl.float32)
        offset = row * (HC * D) + head * D + cols
        residual = tl.load(R + offset, mask=mask, other=0.0).to(tl.float32)
        # Retain BF16 rounding of the combined residual before next-layer norm.
        y_bf16 = tl.fma(block, gate, residual).to(tl.bfloat16)
        tl.store(Y + offset, y_bf16, mask=mask)
        yf = y_bf16.to(tl.float32)
        var = tl.sum(tl.where(mask, yf * yf, 0.0), axis=0) / D
        rstd = 1.0 / tl.sqrt(var + EPS)
        nw = tl.load(NW + head * D + cols, mask=mask, other=0.0).to(tl.float32) + 1.0
        tl.store(YN + offset, (yf * rstd * nw).to(tl.bfloat16), mask=mask)


@triton.jit(do_not_specialize=["ROWS"])
def _combine_and_norm_tiled(
    B,
    R,
    G,
    NW,
    Y,
    YN,
    ROWS,
    SPLITS: tl.constexpr,
    EPS: tl.constexpr,
    HC: tl.constexpr,
    D: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_N)
    sp_offs = tl.arange(0, SPLITS)
    inv_hc: tl.constexpr = 1.0 / HC
    for task in range(tl.program_id(0), ROWS * HC, tl.num_programs(0)):
        row = (task // HC).to(tl.int64)
        head = task % HC
        if SPLITS == 1:
            logit = tl.load(G + row * HC + head).to(tl.float32)
        else:
            logit = tl.sum(tl.load(G + (row * SPLITS + sp_offs) * HC + head), axis=0)
        gate = 2.0 * tl.sigmoid(logit * inv_hc)
        base_r = row * (HC * D) + head * D
        base_b = row * D
        base_nw = head * D
        sq_sum = tl.full((), 0.0, tl.float32)
        for c0 in range(0, D, BLOCK_N):
            cols = c0 + offs
            mask = cols < D
            block = tl.load(B + base_b + cols, mask=mask, other=0.0).to(tl.float32)
            residual = tl.load(R + base_r + cols, mask=mask, other=0.0).to(tl.float32)
            y_bf16 = tl.fma(block, gate, residual).to(tl.bfloat16)
            tl.store(Y + base_r + cols, y_bf16, mask=mask)
            yf = y_bf16.to(tl.float32)
            sq_sum += tl.sum(tl.where(mask, yf * yf, 0.0), axis=0)
        rstd = 1.0 / tl.sqrt(sq_sum / D + EPS)
        for c0 in range(0, D, BLOCK_N):
            cols = c0 + offs
            mask = cols < D
            yf = tl.load(Y + base_r + cols, mask=mask, other=0.0).to(tl.float32)
            nw = tl.load(NW + base_nw + cols, mask=mask, other=0.0).to(tl.float32) + 1.0
            tl.store(YN + base_r + cols, (yf * rstd * nw).to(tl.bfloat16), mask=mask)


# Chunk rows to bound projection temporaries; the output still grows with R.
ROW_BLOCK = 4096
# With a preallocated full output, chunking begins to save combine scratch
# beyond two blocks. Use the same resource boundary for both operations.
DIRECT_ROWS = 2 * ROW_BLOCK


def _hc_pad(hc: int) -> int:
    return max(2, triton.next_power_of_2(hc))


def _mix_project(x, down, up, hc, out):
    hs = out.shape[1]
    hc_pad = _hc_pad(hc)
    hidden = F.linear(x, down)
    activated = torch.empty_like(hidden)
    total = hidden.numel()
    _silu_scaled_bf16[_grid(x, triton.cdiv(total, 1024))](
        hidden, activated, total, 1.0 / float(hc), 1024, enable_fp_fusion=False
    )
    gates = F.linear(activated, up)
    block = min(256, max(16, triton.next_power_of_2(hs)))
    if hc_pad * block > 4096:
        block = max(16, 4096 // hc_pad)
    _mix[_grid(x, x.shape[0] * triton.cdiv(hs, block))](
        x, gates, out, x.shape[0], block, hc, hc_pad, hs, enable_fp_fusion=False
    )


def mix(x, down, up, hc, hs):
    y = x.new_empty((x.shape[0], hs))
    _mix_project(x, down, up, hc, y)
    return y


def mix_chunked(x, down, up, hc, hs):
    out = x.new_empty((x.shape[0], hs))
    for start in range(0, x.shape[0], ROW_BLOCK):
        stop = min(start + ROW_BLOCK, x.shape[0])
        _mix_project(x[start:stop], down, up, hc, out[start:stop])
    return out


def _combine_gates_fp32(normed, weight, hc):
    rows, width = normed.shape
    hc_pad = _hc_pad(hc)
    is_arch35 = get_hardware().generation == Generation.ARCH35
    max_chunk = 4096 if is_arch35 else 2048
    max_split_elems = 16384 if is_arch35 else 8192
    splits = 0
    if rows <= 3:
        splits = 16
    elif rows <= 7:
        splits = 8
    elif rows <= 16:
        splits = 4 if is_arch35 else 8

    if splits > 0:
        min_chunk = triton.next_power_of_2(triton.cdiv(width, splits))
        chunk = max(1024, min_chunk) if width >= 4096 else max(64, min_chunk)
        # Ensure split-k covers full width and fits UB comfortably (arch22 has 192 KB UB).
        if (
            splits * chunk >= width
            and chunk <= max_chunk
            and hc_pad * chunk <= max_split_elems
        ):
            part = torch.empty(
                (rows, splits, hc), dtype=torch.float32, device=normed.device
            )
            _combine_gate_splitk[_grid(normed, rows * splits)](
                normed,
                weight,
                part,
                rows,
                splits,
                chunk,
                hc,
                hc_pad,
                width,
                enable_fp_fusion=False,
            )
            return part, splits

    gates = torch.empty((rows, hc), dtype=torch.float32, device=normed.device)
    block_k = min(2048, max(64, triton.next_power_of_2(width)))
    while block_k > 64 and hc_pad * block_k > 8192:
        block_k //= 2
    _combine_gate_full[_grid(normed, rows)](
        normed, weight, gates, rows, block_k, hc, hc_pad, width, enable_fp_fusion=False
    )
    return gates, 1


def _combine_project(block, residual, normed, weight, hc, out):
    hs = block.shape[1]
    hc_pad = _hc_pad(hc)
    gates, splits = _combine_gates_fp32(normed, weight, hc)
    col_block = min(512, max(16, triton.next_power_of_2(hs)))
    while col_block > 16 and hc_pad * col_block > 4096:
        col_block //= 2
    _combine[_grid(residual, residual.shape[0] * triton.cdiv(hs, col_block))](
        block,
        residual,
        gates,
        out,
        residual.shape[0],
        col_block,
        splits,
        hc,
        hc_pad,
        hs,
        enable_fp_fusion=False,
    )


def combine(block, residual, normed, weight, hc, hs):
    y = torch.empty_like(residual)
    _combine_project(block, residual, normed, weight, hc, y)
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
            hc,
            out[start:stop],
        )
    return out


def _combine_norm_project(
    block, residual, normed, weight, norm_weight, norm_eps, hc, out, out_normed
):
    hs = block.shape[1]
    gates, splits = _combine_gates_fp32(normed, weight, hc)
    rows = residual.shape[0]
    if hs <= _MAX_SINGLE_PASS_NORM:
        _combine_and_norm[_grid(residual, rows * hc)](
            block,
            residual,
            gates,
            norm_weight,
            out,
            out_normed,
            rows,
            splits,
            float(norm_eps),
            hc,
            hs,
            max(16, triton.next_power_of_2(hs)),
            enable_fp_fusion=False,
        )
    else:
        _combine_and_norm_tiled[_grid(residual, rows * hc)](
            block,
            residual,
            gates,
            norm_weight,
            out,
            out_normed,
            rows,
            splits,
            float(norm_eps),
            hc,
            hs,
            _MAX_SINGLE_PASS_NORM,
            enable_fp_fusion=False,
        )


def combine_and_norm(block, residual, normed, weight, norm_weight, norm_eps, hc, hs):
    y = torch.empty_like(residual)
    y_normed = torch.empty_like(residual)
    _combine_norm_project(
        block, residual, normed, weight, norm_weight, norm_eps, hc, y, y_normed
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
            hc,
            out[start:stop],
            out_normed[start:stop],
        )
    return out, out_normed
