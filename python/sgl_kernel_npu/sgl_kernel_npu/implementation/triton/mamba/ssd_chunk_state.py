# Adapted from: https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/ops/mamba/triton_ops/ssd_chunk_state.py
# SPDX-License-Identifier: Apache-2.0

# Copyright (c) 2024, Tri Dao, Albert Gu.
# Ascend adaptation for sgl-kernel-npu:
# * Strides are ``tl.constexpr``: with runtime strides triton-ascend cannot
#   prove the innermost step and degrades tile accesses to scalar gathers
#   (measured ~25x on Ascend A3 in the SSU port of the same family). Real call
#   sites use stable layouts, so each layout compiles once and is cached.
# * The CUDA autotune tables are dropped in favor of a fixed Nemotron-tuned
#   tile; ``_chunk_state_fwd`` writes pure outputs so autotuning is safe in
#   principle, but each tuning candidate reruns the full grid on NPU.
# * ``IS_TRITON_22``-style version branches are removed; triton-ascend 3.6
#   always takes the newer path.

import torch
import triton
import triton.language as tl


@triton.jit
def _chunk_state_fwd_kernel(
    # Pointers to matrices
    x_ptr,
    b_ptr,
    states_ptr,
    dt_ptr,
    dA_cumsum_ptr,
    seq_idx_ptr,
    # Matrix dimensions (runtime: batch/seqlen vary per request)
    hdim,
    dstate,
    chunk_size,
    batch,
    seqlen,
    nheads_ngroups_ratio,
    # Strides: constexpr, see the module note on triton-ascend codegen.
    stride_x_batch: tl.constexpr,
    stride_x_seqlen: tl.constexpr,
    stride_x_head: tl.constexpr,
    stride_x_hdim: tl.constexpr,
    stride_b_batch: tl.constexpr,
    stride_b_seqlen: tl.constexpr,
    stride_b_head: tl.constexpr,
    stride_b_dstate: tl.constexpr,
    stride_states_batch: tl.constexpr,
    stride_states_chunk: tl.constexpr,
    stride_states_head: tl.constexpr,
    stride_states_hdim: tl.constexpr,
    stride_states_dstate: tl.constexpr,
    stride_dt_batch: tl.constexpr,
    stride_dt_chunk: tl.constexpr,
    stride_dt_head: tl.constexpr,
    stride_dt_csize: tl.constexpr,
    stride_dA_cs_batch: tl.constexpr,
    stride_dA_cs_chunk: tl.constexpr,
    stride_dA_cs_head: tl.constexpr,
    stride_dA_cs_csize: tl.constexpr,
    stride_seq_idx_batch: tl.constexpr,
    stride_seq_idx_seqlen: tl.constexpr,
    # Meta-parameters
    HAS_SEQ_IDX: tl.constexpr,
    FULL_CHUNK_SIZE: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    pid_bc = tl.program_id(axis=1).to(tl.int64)
    pid_c = pid_bc // batch
    pid_b = pid_bc - pid_c * batch
    pid_h = tl.program_id(axis=2)
    num_pid_n = tl.cdiv(dstate, BLOCK_SIZE_N)
    pid_m = tl.program_id(axis=0) // num_pid_n
    pid_n = tl.program_id(axis=0) % num_pid_n
    b_ptr += (
        pid_b * stride_b_batch
        + pid_c * chunk_size * stride_b_seqlen
        + (pid_h // nheads_ngroups_ratio) * stride_b_head
    )
    x_ptr += (
        pid_b * stride_x_batch
        + pid_c * chunk_size * stride_x_seqlen
        + pid_h * stride_x_head
    )
    dt_ptr += pid_b * stride_dt_batch + pid_c * stride_dt_chunk + pid_h * stride_dt_head
    dA_cumsum_ptr += (
        pid_b * stride_dA_cs_batch
        + pid_c * stride_dA_cs_chunk
        + pid_h * stride_dA_cs_head
    )
    if HAS_SEQ_IDX:
        seq_idx_ptr += (
            pid_b * stride_seq_idx_batch + pid_c * chunk_size * stride_seq_idx_seqlen
        )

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
    dA_cs_last = tl.load(dA_cumsum_ptr + (chunk_size - 1) * stride_dA_cs_csize).to(
        tl.float32
    )
    dA_cumsum_ptrs = dA_cumsum_ptr + offs_k * stride_dA_cs_csize
    if HAS_SEQ_IDX:
        seq_idx_ptrs = seq_idx_ptr + offs_k * stride_seq_idx_seqlen

    if FULL_CHUNK_SIZE:
        chunk_size_limit = FULL_CHUNK_SIZE
    else:
        chunk_size_limit = min(chunk_size, seqlen - pid_c * chunk_size)
    if HAS_SEQ_IDX:
        seq_idx_last = tl.load(
            seq_idx_ptr + (chunk_size_limit - 1) * stride_seq_idx_seqlen
        )

    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, chunk_size_limit, BLOCK_SIZE_K):
        x = tl.load(
            x_ptrs,
            mask=(offs_m[:, None] < hdim) & (offs_k[None, :] < chunk_size_limit - k),
            other=0.0,
        )
        b = tl.load(
            b_ptrs,
            mask=(offs_k[:, None] < chunk_size_limit - k) & (offs_n[None, :] < dstate),
            other=0.0,
        ).to(tl.float32)
        dA_cs_k = tl.load(
            dA_cumsum_ptrs, mask=offs_k < chunk_size_limit - k, other=0.0
        ).to(tl.float32)
        if HAS_SEQ_IDX:
            seq_idx_k = tl.load(
                seq_idx_ptrs, mask=offs_k < chunk_size_limit - k, other=-1
            )
        dt_k = tl.load(dt_ptrs, mask=offs_k < chunk_size_limit - k, other=0.0).to(
            tl.float32
        )
        if not HAS_SEQ_IDX:
            scale = tl.exp(dA_cs_last - dA_cs_k) * dt_k
        else:
            # Only tokens of the request owning the chunk tail contribute;
            # the inter-chunk passing stage resolves the mixed chunks.
            scale = tl.where(
                seq_idx_k == seq_idx_last, tl.exp(dA_cs_last - dA_cs_k) * dt_k, 0.0
            )
        b *= scale[:, None]
        b = b.to(x_ptr.dtype.element_ty)
        acc += tl.dot(x, b)
        x_ptrs += BLOCK_SIZE_K * stride_x_seqlen
        b_ptrs += BLOCK_SIZE_K * stride_b_seqlen
        dt_ptrs += BLOCK_SIZE_K * stride_dt_csize
        dA_cumsum_ptrs += BLOCK_SIZE_K * stride_dA_cs_csize
        if HAS_SEQ_IDX:
            seq_idx_ptrs += BLOCK_SIZE_K * stride_seq_idx_seqlen
    states = acc.to(states_ptr.dtype.element_ty)

    states_ptr += (
        pid_b * stride_states_batch
        + pid_c * stride_states_chunk
        + pid_h * stride_states_head
    )
    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    states_ptrs = states_ptr + (
        offs_m[:, None] * stride_states_hdim + offs_n[None, :] * stride_states_dstate
    )
    c_mask = (offs_m[:, None] < hdim) & (offs_n[None, :] < dstate)
    tl.store(states_ptrs, states, mask=c_mask)


@triton.jit
def _chunk_state_varlen_kernel(
    # Pointers to matrices
    x_ptr,
    b_ptr,
    dt_ptr,
    dA_cumsum_ptr,
    chunk_states_ptr,
    cu_seqlens_ptr,
    states_ptr,
    initstates_ptr,
    # Matrix dimensions
    hdim,
    dstate,
    chunk_size,
    seqlen,
    nheads_ngroups_ratio,
    # Strides: constexpr, see the module note on triton-ascend codegen.
    stride_x_seqlen: tl.constexpr,
    stride_x_head: tl.constexpr,
    stride_x_hdim: tl.constexpr,
    stride_b_seqlen: tl.constexpr,
    stride_b_head: tl.constexpr,
    stride_b_dstate: tl.constexpr,
    stride_dt_chunk: tl.constexpr,
    stride_dt_head: tl.constexpr,
    stride_dt_csize: tl.constexpr,
    stride_dA_cs_chunk: tl.constexpr,
    stride_dA_cs_head: tl.constexpr,
    stride_dA_cs_csize: tl.constexpr,
    stride_chunk_states_chunk: tl.constexpr,
    stride_chunk_states_head: tl.constexpr,
    stride_chunk_states_hdim: tl.constexpr,
    stride_chunk_states_dstate: tl.constexpr,
    stride_states_batch: tl.constexpr,
    stride_states_head: tl.constexpr,
    stride_states_hdim: tl.constexpr,
    stride_states_dstate: tl.constexpr,
    stride_init_states_batch: tl.constexpr,
    stride_init_states_head: tl.constexpr,
    stride_init_states_hdim: tl.constexpr,
    stride_init_states_dstate: tl.constexpr,
    # Meta-parameters
    HAS_INITSTATES: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    pid_b = tl.program_id(axis=1)
    pid_h = tl.program_id(axis=2)
    num_pid_n = tl.cdiv(dstate, BLOCK_SIZE_N)
    pid_m = tl.program_id(axis=0) // num_pid_n
    pid_n = tl.program_id(axis=0) % num_pid_n
    start_idx = tl.load(cu_seqlens_ptr + pid_b)
    end_idx = tl.load(cu_seqlens_ptr + pid_b + 1)
    # Interleaved tracking bounds also generate empty or reversed intervals.
    valid = (start_idx >= 0) & (start_idx < end_idx) & (end_idx <= seqlen)
    safe_end = tl.where(valid, end_idx, 1)
    pid_c = (safe_end - 1) // chunk_size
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
        # if there are init states provided, we differentiate between states
        # (boundary conditions at a chunk boundary) and initstates (boundary
        # conditions when a new example in a cont batch starts)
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
        dA_cumsum_ptr + (safe_end - pid_c * chunk_size - 1) * stride_dA_cs_csize,
        mask=valid,
        other=0.0,
    ).to(tl.float32)
    dA_cumsum_ptrs = dA_cumsum_ptr + offs_k * stride_dA_cs_csize

    chunk_size_limit = tl.where(valid, safe_end - pid_c * chunk_size, 0)
    start_idx_cur = tl.maximum(start_idx - pid_c * chunk_size, 0)

    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, chunk_size_limit, BLOCK_SIZE_K):
        # No lower-bound load mask on x/b: triton-ascend miscompiles tile
        # loads whose mask depends on the runtime request boundary (UB
        # misalign), and it is mathematically redundant here -- the scale
        # below already zeroes every column before the request starts, and
        # packed rows hold real tokens (never NaN), so garbage x/b columns
        # contribute exactly zero.
        x = tl.load(
            x_ptrs,
            mask=(offs_m[:, None] < hdim) & (offs_k[None, :] < chunk_size_limit - k),
            other=0.0,
        )
        b = tl.load(
            b_ptrs,
            mask=(offs_k[:, None] < chunk_size_limit - k) & (offs_n[None, :] < dstate),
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

    # Load each boundary state in its original dtype before converting the
    # tile to FP32. The chunk and initial state buffers can have different dtypes.
    state_mask = (offs_m[:, None] < hdim) & (offs_n[None, :] < dstate)
    chunk_start = pid_c * chunk_size
    if valid:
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
    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    states_ptrs = states_ptr + (
        offs_m[:, None] * stride_states_hdim + offs_n[None, :] * stride_states_dstate
    )
    c_mask = (offs_m[:, None] < hdim) & (offs_n[None, :] < dstate)
    tl.store(states_ptrs, states, mask=c_mask)


def _chunk_state_fwd(
    B,
    x,
    dt,
    dA_cumsum,
    seq_idx=None,
    states=None,
    states_in_fp32=True,
    _block_size_m=None,
    _block_size_n=None,
    _block_size_k=None,
):
    """Per-chunk state: states[b, c] = x^T (B * scale) for each head.

    All tensors follow the SGLang Triton baseline convention: x
    [batch, seqlen, nheads, headdim], B [batch, seqlen, ngroups, dstate],
    dt/dA_cumsum [batch, nheads, nchunks, chunk_size] (FP32, chunk-ordered),
    states [batch, nchunks, nheads, headdim, dstate]. ``_block_size_*``
    override the hand-tuned tiles for sweeps only.
    """
    batch, seqlen, nheads, headdim = x.shape
    _, _, nchunks, chunk_size = dt.shape
    _, _, ngroups, dstate = B.shape
    if states is not None:
        assert states.shape == (batch, nchunks, nheads, headdim, dstate)
    else:
        states_dtype = torch.float32 if states_in_fp32 else B.dtype
        states = torch.empty(
            (batch, nchunks, nheads, headdim, dstate),
            device=x.device,
            dtype=states_dtype,
        )

    use_wide_tile = (
        _block_size_m is None
        and nchunks > 1
        and dstate == 128
        and (headdim, chunk_size) in ((64, 128), (80, 256))
        and x.dtype == B.dtype == torch.bfloat16
        and states.dtype == torch.float32
        and x.stride(-1) == B.stride(-1) == 1
        and states.is_contiguous()
    )
    launch_options = {}
    if _block_size_m is not None:
        BLOCK_M, BLOCK_N, BLOCK_K = _block_size_m, _block_size_n, _block_size_k
    elif use_wide_tile:
        # Ascend A3: cover the entire state dimension in one tile and
        # consume twice as many tokens per dot as the general configuration.
        BLOCK_M, BLOCK_N, BLOCK_K = 64, 128, 128
        launch_options = {"num_warps": 4, "num_stages": 1}
    else:
        BLOCK_M, BLOCK_N, BLOCK_K = 64, 64, 64
    # A full 128-token chunk is a single dot with compile-time token bounds.
    # For 256-token chunks the runtime loop benchmarks faster.
    full_chunk_size = (
        chunk_size
        if use_wide_tile and chunk_size == BLOCK_K and seqlen == nchunks * chunk_size
        else 0
    )

    def grid(META):
        return (
            triton.cdiv(headdim, META["BLOCK_SIZE_M"])
            * triton.cdiv(dstate, META["BLOCK_SIZE_N"]),
            batch * nchunks,
            nheads,
        )

    with torch.get_device_module(x.device).device(x.device.index):
        _chunk_state_fwd_kernel[grid](
            x,
            B,
            states,
            dt,
            dA_cumsum,
            seq_idx,
            headdim,
            dstate,
            chunk_size,
            batch,
            seqlen,
            nheads // ngroups,
            x.stride(0),
            x.stride(1),
            x.stride(2),
            x.stride(3),
            B.stride(0),
            B.stride(1),
            B.stride(2),
            B.stride(-1),
            states.stride(0),
            states.stride(1),
            states.stride(2),
            states.stride(3),
            states.stride(4),
            dt.stride(0),
            dt.stride(2),
            dt.stride(1),
            dt.stride(3),
            dA_cumsum.stride(0),
            dA_cumsum.stride(2),
            dA_cumsum.stride(1),
            dA_cumsum.stride(3),
            *(
                (seq_idx.stride(0), seq_idx.stride(1))
                if seq_idx is not None
                else (0, 0)
            ),
            HAS_SEQ_IDX=seq_idx is not None,
            FULL_CHUNK_SIZE=full_chunk_size,
            BLOCK_SIZE_M=BLOCK_M,
            BLOCK_SIZE_N=BLOCK_N,
            BLOCK_SIZE_K=BLOCK_K,
            **launch_options,
        )
    return states


def chunk_state_varlen(
    B,
    x,
    dt,
    dA_cumsum,
    cu_seqlens,
    chunk_states,
    initial_states=None,
    _block_size_m=None,
    _block_size_n=None,
    _block_size_k=None,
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

    if batch == 0:
        return states
    if total_seqlen == 0:
        return states.zero_()

    if _block_size_m is not None:
        BLOCK_M, BLOCK_N, BLOCK_K = _block_size_m, _block_size_n, _block_size_k
    else:
        BLOCK_M, BLOCK_N, BLOCK_K = 64, 64, 64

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
