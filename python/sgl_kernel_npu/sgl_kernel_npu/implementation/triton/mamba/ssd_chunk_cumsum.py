# Adapted from: https://github.com/vllm-project/vllm/tree/main/vllm/model_executor/layers/mamba/ops/ssd_chunk_state.py

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Copyright (c) 2024, Tri Dao, Albert Gu.
# Adapted from https://github.com/state-spaces/mamba/blob/v2.2.4/mamba_ssm/ops/triton/ssd_chunk_state.py


import torch
import triton
import triton.language as tl


@triton.jit
def _softplus(dt):
    exp_dt = tl.exp(tl.minimum(dt, 20.0))
    # Use the log1p series to retain small values.
    small = exp_dt * (1.0 + exp_dt * (-0.5 + exp_dt / 3.0))
    value = tl.where(exp_dt < 0.01, small, tl.log(1.0 + exp_dt))
    return tl.where(dt <= 20.0, value, dt)


@triton.jit
def _chunk_cumsum_fwd_kernel(
    dt_ptr,
    A_ptr,
    dt_bias_ptr,
    dt_out_ptr,
    dA_cumsum_ptr,
    seqlen,
    nheads,
    chunk_size,
    dt_min,
    dt_max,
    stride_dt_batch,
    stride_dt_seqlen,
    stride_dt_head,
    stride_A_head,
    stride_dt_bias_head,
    stride_dt_out_batch,
    stride_dt_out_chunk,
    stride_dt_out_head,
    stride_dt_out_csize,
    stride_dA_cs_batch,
    stride_dA_cs_chunk,
    stride_dA_cs_head,
    stride_dA_cs_csize,
    DT_SOFTPLUS: tl.constexpr,
    HAS_DT_BIAS: tl.constexpr,
    WIDE_OFFSETS: tl.constexpr,
    BLOCK_SIZE_CHUNK: tl.constexpr,
    BLOCK_SIZE_H: tl.constexpr = 16,
):
    pid_b = tl.program_id(axis=0).to(tl.int64)

    pid_c = tl.program_id(axis=1).to(tl.int64)
    pid_h = tl.program_id(axis=2)
    dt_ptr += pid_b * stride_dt_batch + pid_c * chunk_size * stride_dt_seqlen
    dt_out_ptr += pid_b * stride_dt_out_batch + pid_c * stride_dt_out_chunk
    dA_cumsum_ptr += pid_b * stride_dA_cs_batch + pid_c * stride_dA_cs_chunk

    offs_h = pid_h * BLOCK_SIZE_H + tl.arange(0, BLOCK_SIZE_H)
    offs_c = tl.arange(0, BLOCK_SIZE_CHUNK)
    if WIDE_OFFSETS:
        offs_h = offs_h.to(tl.int64)
        offs_c = offs_c.to(tl.int64)
    dt_ptrs = dt_ptr + (
        offs_c[:, None] * stride_dt_seqlen + offs_h[None, :] * stride_dt_head
    )
    A_ptrs = A_ptr + offs_h * stride_A_head
    dt_out_ptrs = dt_out_ptr + (
        offs_c[:, None] * stride_dt_out_csize + offs_h[None, :] * stride_dt_out_head
    )
    dA_cs_ptrs = dA_cumsum_ptr + (
        offs_c[:, None] * stride_dA_cs_csize + offs_h[None, :] * stride_dA_cs_head
    )
    chunk_size_limit = min(chunk_size, seqlen - pid_c * chunk_size)

    dt = tl.load(
        dt_ptrs,
        mask=(offs_c[:, None] < chunk_size_limit) & (offs_h[None, :] < nheads),
        other=0.0,
    ).to(tl.float32)
    if HAS_DT_BIAS:
        dt_bias = tl.load(
            dt_bias_ptr + offs_h * stride_dt_bias_head, mask=offs_h < nheads, other=0.0
        ).to(tl.float32)
        dt += dt_bias[None, :]
    if DT_SOFTPLUS:
        dt = _softplus(dt)
    dt = tl.minimum(tl.maximum(dt, dt_min), dt_max)
    dt = tl.where(
        (offs_c[:, None] < chunk_size_limit) & (offs_h[None, :] < nheads), dt, 0.0
    )
    tl.store(
        dt_out_ptrs,
        dt,
        mask=(offs_c[:, None] < chunk_size) & (offs_h[None, :] < nheads),
    )
    A = tl.load(A_ptrs, mask=offs_h < nheads, other=0.0).to(tl.float32)
    dA = dt * A[None, :]
    if BLOCK_SIZE_CHUNK >= 128:
        # Scan 32-token blocks, then add their preceding totals.
        nblk: tl.constexpr = BLOCK_SIZE_CHUNK // 32
        blocks = tl.reshape(dA, (nblk, 32, BLOCK_SIZE_H))
        partial = tl.cumsum(blocks, axis=1)
        totals = tl.sum(blocks, axis=1)
        # Use the previous prefix to avoid cancellation.
        block_idx = tl.arange(0, nblk)
        previous = tl.broadcast_to(
            tl.maximum(block_idx - 1, 0)[:, None], (nblk, BLOCK_SIZE_H)
        )
        offsets = tl.gather(tl.cumsum(totals, axis=0), previous, axis=0)
        offsets = tl.where(block_idx[:, None] == 0, 0.0, offsets)
        dA_cs = tl.reshape(
            partial + offsets[:, None, :], (BLOCK_SIZE_CHUNK, BLOCK_SIZE_H)
        )
    else:
        dA_cs = tl.cumsum(dA, axis=0)
    tl.store(
        dA_cs_ptrs,
        dA_cs,
        mask=(offs_c[:, None] < chunk_size) & (offs_h[None, :] < nheads),
    )


def _chunk_cumsum_fwd(
    dt,
    A,
    chunk_size,
    dt_bias=None,
    dt_softplus=False,
    dt_limit=(0.0, float("inf")),
):
    batch, seqlen, nheads = dt.shape
    nchunks = triton.cdiv(seqlen, chunk_size)
    dt_out = torch.empty(
        batch, nheads, nchunks, chunk_size, device=dt.device, dtype=torch.float32
    )
    dA_cumsum = torch.empty(
        batch, nheads, nchunks, chunk_size, device=dt.device, dtype=torch.float32
    )
    if dt_out.numel() == 0:
        return dA_cumsum, dt_out

    # Vector loads with strided heads can exceed the unified buffer budget.
    if dt.stride(-1) != 1:
        dt = dt.contiguous()
    if A.stride(0) != 1:
        A = A.contiguous()
    if dt_bias is not None and dt_bias.stride(0) != 1:
        dt_bias = dt_bias.contiguous()
    block_chunk = triton.next_power_of_2(chunk_size)
    # Keep the scan tile at about 4096 elements when the chunk permits it.
    block_heads = min(triton.next_power_of_2(nheads), max(1, 4096 // block_chunk))
    wide_offsets = (
        max(
            (nheads - 1) * dt.stride(2) + (chunk_size - 1) * dt.stride(1),
            (nheads - 1) * A.stride(0),
            (nheads - 1) * dt_bias.stride(0) if dt_bias is not None else 0,
            nheads * dt_out.stride(1) - 1,
        )
        >= 2**31
    )
    grid = (batch, nchunks, triton.cdiv(nheads, block_heads))
    with torch.get_device_module(dt.device).device(dt.device.index):
        _chunk_cumsum_fwd_kernel[grid](
            dt,
            A,
            dt_bias,
            dt_out,
            dA_cumsum,
            seqlen,
            nheads,
            chunk_size,
            dt_limit[0],
            dt_limit[1],
            dt.stride(0),
            dt.stride(1),
            dt.stride(2),
            A.stride(0),
            dt_bias.stride(0) if dt_bias is not None else 0,
            dt_out.stride(0),
            dt_out.stride(2),
            dt_out.stride(1),
            dt_out.stride(3),
            dA_cumsum.stride(0),
            dA_cumsum.stride(2),
            dA_cumsum.stride(1),
            dA_cumsum.stride(3),
            dt_softplus,
            HAS_DT_BIAS=dt_bias is not None,
            WIDE_OFFSETS=wide_offsets,
            BLOCK_SIZE_CHUNK=block_chunk,
            BLOCK_SIZE_H=block_heads,
        )
    return dA_cumsum, dt_out
