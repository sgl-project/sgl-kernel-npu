# Adapted from: https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/ops/mamba/triton_ops/ssd_chunk_state.py
# SPDX-License-Identifier: Apache-2.0

# Copyright (c) 2024, Tri Dao, Albert Gu.

"""Triton SSD chunk operator."""

import torch
import triton
import triton.language as tl


@triton.jit
def _chunk_state_varlen_kernel(
    x_ptr,
    b_ptr,
    dt_ptr,
    dA_cumsum_ptr,
    chunk_states_ptr,
    cu_seqlens_ptr,
    states_ptr,
    initstates_ptr,
    hdim,
    dstate,
    chunk_size,
    seqlen,
    nheads_ngroups_ratio,
    stride_x_seqlen,
    stride_x_head,
    stride_x_hdim: tl.constexpr,
    stride_b_seqlen,
    stride_b_head,
    stride_b_dstate: tl.constexpr,
    stride_dt_chunk,
    stride_dt_head,
    stride_dt_csize: tl.constexpr,
    stride_dA_cs_chunk,
    stride_dA_cs_head,
    stride_dA_cs_csize: tl.constexpr,
    stride_chunk_states_chunk,
    stride_chunk_states_head,
    stride_chunk_states_hdim: tl.constexpr,
    stride_chunk_states_dstate: tl.constexpr,
    stride_states_batch,
    stride_states_head,
    stride_states_hdim: tl.constexpr,
    stride_states_dstate: tl.constexpr,
    stride_init_states_batch,
    stride_init_states_head,
    stride_init_states_hdim: tl.constexpr,
    stride_init_states_dstate: tl.constexpr,
    HAS_INITSTATES: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    pid_b = tl.program_id(axis=1).to(tl.int64)
    pid_h = tl.program_id(axis=2).to(tl.int64)
    num_pid_n = tl.cdiv(dstate, BLOCK_SIZE_N)
    pid_m = tl.program_id(axis=0) // num_pid_n
    pid_n = tl.program_id(axis=0) % num_pid_n
    start_idx = tl.load(cu_seqlens_ptr + pid_b)
    end_idx = tl.load(cu_seqlens_ptr + pid_b + 1)
    if start_idx >= end_idx:
        offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        ptrs = (
            states_ptr
            + pid_b * stride_states_batch
            + pid_h * stride_states_head
            + offs_m[:, None] * stride_states_hdim
            + offs_n[None, :] * stride_states_dstate
        )
        zeros = tl.zeros(
            (BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=states_ptr.dtype.element_ty
        )
        tl.store(
            ptrs, zeros, mask=(offs_m[:, None] < hdim) & (offs_n[None, :] < dstate)
        )
    else:
        pid_c = ((end_idx - 1) // chunk_size).to(tl.int64)
        b_ptr += (
            pid_c * chunk_size * stride_b_seqlen
            + (pid_h // nheads_ngroups_ratio) * stride_b_head
        )
        x_ptr += pid_c * chunk_size * stride_x_seqlen + pid_h * stride_x_head
        dt_ptr += pid_c * stride_dt_chunk + pid_h * stride_dt_head
        dA_cumsum_ptr += pid_c * stride_dA_cs_chunk + pid_h * stride_dA_cs_head
        chunk_states_ptr += (
            pid_c * stride_chunk_states_chunk + pid_h * stride_chunk_states_head
        )

        if HAS_INITSTATES:
            initstates_ptr += pid_h * stride_init_states_head

        offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        offs_k = tl.arange(0, BLOCK_SIZE_K)
        x_ptrs = x_ptr + (
            offs_m[:, None] * stride_x_hdim + offs_k[None, :] * stride_x_seqlen
        )
        b_ptrs = b_ptr + (
            offs_n[None, :] * stride_b_dstate + offs_k[:, None] * stride_b_seqlen
        )
        dt_ptrs = dt_ptr + offs_k * stride_dt_csize
        dA_cs_last = tl.load(
            dA_cumsum_ptr + (end_idx - pid_c * chunk_size - 1) * stride_dA_cs_csize,
        ).to(tl.float32)
        dA_cumsum_ptrs = dA_cumsum_ptr + offs_k * stride_dA_cs_csize

        chunk_size_limit = end_idx - pid_c * chunk_size
        start_idx_cur = tl.maximum(start_idx - pid_c * chunk_size, 0)

        acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        for k in range(0, chunk_size_limit, BLOCK_SIZE_K):
            # The scale masks tokens before the request starts.
            x = tl.load(
                x_ptrs,
                mask=(offs_m[:, None] < hdim)
                & (offs_k[None, :] < chunk_size_limit - k),
                other=0.0,
            )
            b = tl.load(
                b_ptrs,
                mask=(offs_k[:, None] < chunk_size_limit - k)
                & (offs_n[None, :] < dstate),
                other=0.0,
            ).to(tl.float32)
            dA_cs_k = tl.load(
                dA_cumsum_ptrs, mask=offs_k < chunk_size_limit - k, other=0.0
            ).to(tl.float32)
            dt_k = tl.load(dt_ptrs, mask=offs_k < chunk_size_limit - k, other=0.0).to(
                tl.float32
            )
            scale = tl.where(
                (offs_k >= start_idx_cur - k) & (offs_k < chunk_size_limit - k),
                tl.exp(dA_cs_last - dA_cs_k) * dt_k,
                0.0,
            )
            b *= scale[:, None]
            b = b.to(x_ptr.dtype.element_ty)
            acc += tl.dot(x, b)
            x_ptrs += BLOCK_SIZE_K * stride_x_seqlen
            b_ptrs += BLOCK_SIZE_K * stride_b_seqlen
            dt_ptrs += BLOCK_SIZE_K * stride_dt_csize
            dA_cumsum_ptrs += BLOCK_SIZE_K * stride_dA_cs_csize

        state_mask = (offs_m[:, None] < hdim) & (offs_n[None, :] < dstate)
        chunk_start = pid_c * chunk_size
        if start_idx < chunk_start:
            past_states_ptrs = chunk_states_ptr + (
                offs_m[:, None] * stride_chunk_states_hdim
                + offs_n[None, :] * stride_chunk_states_dstate
            )
            past_states = tl.load(past_states_ptrs, mask=state_mask, other=0.0).to(
                tl.float32
            )
            acc += past_states * tl.exp(dA_cs_last)
        elif HAS_INITSTATES:
            initial_states_ptrs = initstates_ptr + (
                pid_b * stride_init_states_batch
                + offs_m[:, None] * stride_init_states_hdim
                + offs_n[None, :] * stride_init_states_dstate
            )
            initial_states = tl.load(
                initial_states_ptrs, mask=state_mask, other=0.0
            ).to(tl.float32)
            boundary = tl.load(
                dA_cumsum_ptr + (start_idx - chunk_start - 1) * stride_dA_cs_csize,
                mask=start_idx > chunk_start,
                other=0.0,
            ).to(tl.float32)
            acc += initial_states * tl.exp(dA_cs_last - boundary)

        states = acc.to(states_ptr.dtype.element_ty)

        states_ptr += pid_b * stride_states_batch + pid_h * stride_states_head
        states_ptrs = states_ptr + (
            offs_m[:, None] * stride_states_hdim
            + offs_n[None, :] * stride_states_dstate
        )
        c_mask = (offs_m[:, None] < hdim) & (offs_n[None, :] < dstate)
        tl.store(states_ptrs, states, mask=c_mask)


def chunk_state_varlen(
    B,
    x,
    dt,
    dA_cumsum,
    cu_seqlens,
    chunk_states,
    initial_states=None,
):
    """Final per-request state of a packed varlen batch.

    Inputs are the packed forms: x [total, nheads, headdim], B
    [total, ngroups, dstate], dt/dA_cumsum [nheads, nchunks, chunk_size],
    chunk_states [nchunks, nheads, headdim, dstate]; cu_seqlens [R+1]
    delimits requests. Returns states [R, nheads, headdim, dstate].
    """
    total_seqlen, nheads, headdim = x.shape
    _, nchunks, chunk_size = dt.shape
    _, ngroups, dstate = B.shape
    batch = cu_seqlens.shape[0] - 1
    cu_seqlens = cu_seqlens.contiguous()

    if initial_states is not None:
        assert initial_states.shape == (batch, nheads, headdim, dstate)

    states = torch.empty(
        batch,
        nheads,
        headdim,
        dstate,
        dtype=chunk_states.dtype,
        device=chunk_states.device,
    )

    if states.numel() == 0:
        return states
    if total_seqlen == 0:
        return states.zero_()

    BLOCK_M = BLOCK_N = BLOCK_K = 64

    def grid(META):
        return (
            triton.cdiv(headdim, META["BLOCK_SIZE_M"])
            * triton.cdiv(dstate, META["BLOCK_SIZE_N"]),
            batch,
            nheads,
        )

    with torch.get_device_module(x.device).device(x.device.index):
        _chunk_state_varlen_kernel[grid](
            x,
            B,
            dt,
            dA_cumsum,
            chunk_states,
            cu_seqlens,
            states,
            initial_states,
            headdim,
            dstate,
            chunk_size,
            total_seqlen,
            nheads // ngroups,
            x.stride(0),
            x.stride(1),
            x.stride(2),
            B.stride(0),
            B.stride(1),
            B.stride(2),
            dt.stride(1),
            dt.stride(0),
            dt.stride(2),
            dA_cumsum.stride(1),
            dA_cumsum.stride(0),
            dA_cumsum.stride(2),
            chunk_states.stride(0),
            chunk_states.stride(1),
            chunk_states.stride(2),
            chunk_states.stride(3),
            states.stride(0),
            states.stride(1),
            states.stride(2),
            states.stride(3),
            *(
                (
                    initial_states.stride(0),
                    initial_states.stride(1),
                    initial_states.stride(2),
                    initial_states.stride(3),
                )
                if initial_states is not None
                else (0, 0, 0, 0)
            ),
            HAS_INITSTATES=initial_states is not None,
            BLOCK_SIZE_M=BLOCK_M,
            BLOCK_SIZE_N=BLOCK_N,
            BLOCK_SIZE_K=BLOCK_K,
        )
    return states
