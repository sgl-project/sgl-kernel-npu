# Adapted from: https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/ops/mamba/triton_ops/ssd_chunk_scan.py
# SPDX-License-Identifier: Apache-2.0

# Copyright (c) 2024, Tri Dao, Albert Gu.
# Ascend adaptation for sgl-kernel-npu:
# * Strides AND static dims (chunk_size/hdim/dstate) are ``tl.constexpr``.
#   With runtime values in tile addresses/masks, triton-ascend degrades the
#   generated code by two orders of magnitude (measured: a same-shape pure
#   dot runs 86us, the scan body with runtime-c_off addresses 7.8ms).
# * The pseudo-chunk offset ``c_off`` is folded into the base pointers as
#   a scalar add, so every tile address/mask follows compile-time patterns;
#   the causal mask uses block-relative coordinates where ``c_off``
#   cancels. Runtime values (request bounds) only steer loop trip counts
#   and the final store mask.
# * The CUDA autotune tables are dropped in favor of a fixed
#   Nemotron-tuned tile; ``IS_TRITON_22`` is pinned to the newer path.

import torch
import triton
import triton.language as tl

from ...ssd_metadata import packed_request_start_rows


@triton.jit
def _chunk_scan_param_kernel(
    cb_ptr,
    x_ptr,
    z_ptr,
    out_ptr,
    out_x_ptr,
    dt_ptr,
    dA_cumsum_ptr,
    C_ptr,
    states_ptr,
    D_ptr,
    initstates_ptr,
    # Per-segment scalar arguments: every request-bound value enters as a
    # plain int/float parameter (measured to not degrade triton-ascend
    # codegen), never as a tensor load or a branch.
    c_base,
    c_off,
    limit_m,
    init_row,
    # Matrix dimensions: batch/seqlen vary per call; the model-side dims
    # are constexpr so tile addresses and masks stay compile-time.
    batch,
    seqlen,
    nheads_ngroups_ratio,
    chunk_size: tl.constexpr,
    hdim: tl.constexpr,
    dstate: tl.constexpr,
    # Strides: constexpr, see the module note on triton-ascend codegen.
    stride_cb_batch: tl.constexpr,
    stride_cb_chunk: tl.constexpr,
    stride_cb_head: tl.constexpr,
    stride_cb_csize_m: tl.constexpr,
    stride_cb_csize_k: tl.constexpr,
    stride_x_batch: tl.constexpr,
    stride_x_seqlen: tl.constexpr,
    stride_x_head: tl.constexpr,
    stride_x_hdim: tl.constexpr,
    stride_z_batch: tl.constexpr,
    stride_z_seqlen: tl.constexpr,
    stride_z_head: tl.constexpr,
    stride_z_hdim: tl.constexpr,
    stride_out_batch: tl.constexpr,
    stride_out_seqlen: tl.constexpr,
    stride_out_head: tl.constexpr,
    stride_out_hdim: tl.constexpr,
    stride_out_x_batch: tl.constexpr,
    stride_out_x_seqlen: tl.constexpr,
    stride_out_x_head: tl.constexpr,
    stride_out_x_hdim: tl.constexpr,
    stride_dt_batch: tl.constexpr,
    stride_dt_chunk: tl.constexpr,
    stride_dt_head: tl.constexpr,
    stride_dt_csize: tl.constexpr,
    stride_dA_cs_batch: tl.constexpr,
    stride_dA_cs_chunk: tl.constexpr,
    stride_dA_cs_head: tl.constexpr,
    stride_dA_cs_csize: tl.constexpr,
    stride_C_batch: tl.constexpr,
    stride_C_seqlen: tl.constexpr,
    stride_C_head: tl.constexpr,
    stride_C_dstate: tl.constexpr,
    stride_states_batch: tl.constexpr,
    stride_states_chunk: tl.constexpr,
    stride_states_head: tl.constexpr,
    stride_states_hdim: tl.constexpr,
    stride_states_dstate: tl.constexpr,
    stride_init_states_batch: tl.constexpr,
    stride_init_states_head: tl.constexpr,
    stride_init_states_hdim: tl.constexpr,
    stride_init_states_dstate: tl.constexpr,
    stride_D_head: tl.constexpr,
    # Meta-parameters
    IS_CAUSAL: tl.constexpr,
    HAS_D: tl.constexpr,
    D_HAS_HDIM: tl.constexpr,
    HAS_Z: tl.constexpr,
    PREV_STATE: tl.constexpr,
    PREV_INIT: tl.constexpr,
    BLOCK_SIZE_DSTATE: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    pid_bc = tl.program_id(axis=1).to(tl.int64)
    pid_c = pid_bc // batch
    pid_b = pid_bc - pid_c * batch
    c_idx = c_base + pid_c
    pid_h = tl.program_id(axis=2)
    num_pid_n = tl.cdiv(hdim, BLOCK_SIZE_N)
    pid_m = tl.program_id(axis=0) // num_pid_n
    pid_n = tl.program_id(axis=0) % num_pid_n

    # Fold the pseudo-chunk offset into the base pointers as scalar adds:
    # every tile address below is then a compile-time pattern in the
    # block-relative coordinates (c_off + relative == absolute).
    cb_ptr += (
        pid_b * stride_cb_batch
        + c_idx * stride_cb_chunk
        + (pid_h // nheads_ngroups_ratio) * stride_cb_head
        + c_off * stride_cb_csize_m
        + c_off * stride_cb_csize_k
    )
    x_ptr += (
        pid_b * stride_x_batch
        + c_idx * chunk_size * stride_x_seqlen
        + c_off * stride_x_seqlen
        + pid_h * stride_x_head
    )
    dt_ptr += (
        pid_b * stride_dt_batch
        + c_idx * stride_dt_chunk
        + c_off * stride_dt_csize
        + pid_h * stride_dt_head
    )
    dA_cumsum_ptr += (
        pid_b * stride_dA_cs_batch
        + c_idx * stride_dA_cs_chunk
        + c_off * stride_dA_cs_csize
        + pid_h * stride_dA_cs_head
    )
    C_ptr += (
        pid_b * stride_C_batch
        + c_idx * chunk_size * stride_C_seqlen
        + c_off * stride_C_seqlen
        + (pid_h // nheads_ngroups_ratio) * stride_C_head
    )
    out_ptr += (
        pid_b * stride_out_batch
        + c_idx * chunk_size * stride_out_seqlen
        + c_off * stride_out_seqlen
        + pid_h * stride_out_head
    )
    if HAS_Z:
        z_ptr += (
            pid_b * stride_z_batch
            + c_idx * chunk_size * stride_z_seqlen
            + c_off * stride_z_seqlen
            + pid_h * stride_z_head
        )
        out_x_ptr += (
            pid_b * stride_out_x_batch
            + c_idx * chunk_size * stride_out_x_seqlen
            + c_off * stride_out_x_seqlen
            + pid_h * stride_out_x_head
        )

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    # Array-bound masks live in absolute chunk coordinates: the cb/dA
    # rows span [0, chunk_size) of the physical chunk, i.e.
    # [0, chunk_size - c_off) block-relative.
    dA_cs_m = tl.load(
        dA_cumsum_ptr + offs_m * stride_dA_cs_csize,
        mask=offs_m < chunk_size - c_off,
        other=0.0,
    ).to(tl.float32)

    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    if PREV_INIT:
        # Warm-prefix request head: the previous state is the request's
        # initial state (host-selected row). The decay boundary is one
        # slot before the pseudo head -- always base - 1 (the base
        # already folds c_off), skipped when the head is the chunk start.
        prev_ptr = (
            initstates_ptr
            + init_row * stride_init_states_batch
            + pid_h * stride_init_states_head
        )
        boundary = tl.load(
            dA_cumsum_ptr - stride_dA_cs_csize,
            mask=c_off > 0,
            other=0.0,
        ).to(tl.float32)
        scale_base = dA_cs_m - boundary
    elif PREV_STATE:
        # Interior / tail block: the passing stage left the chunk-entry
        # state in states[b, c_idx]; decay from the chunk start.
        prev_ptr = (
            states_ptr
            + pid_b * stride_states_batch
            + c_idx * stride_states_chunk
            + pid_h * stride_states_head
        )
        scale_base = dA_cs_m
    else:
        # Cold-start request head: no inter-chunk contribution at all.
        scale_base = dA_cs_m

    if PREV_INIT or PREV_STATE:
        STATE_TILE: tl.constexpr = (
            BLOCK_SIZE_DSTATE if BLOCK_SIZE_DSTATE <= 128 else BLOCK_SIZE_K
        )
        prev_hdim_stride = stride_init_states_hdim if PREV_INIT else stride_states_hdim
        prev_dstate_stride = (
            stride_init_states_dstate if PREV_INIT else stride_states_dstate
        )
        for k in range(tl.cdiv(dstate, STATE_TILE)):
            offs_k_dstate = k * STATE_TILE + tl.arange(0, STATE_TILE)
            C_tile = tl.load(
                C_ptr
                + offs_m[:, None] * stride_C_seqlen
                + offs_k_dstate[None, :] * stride_C_dstate,
                mask=(offs_m[:, None] < limit_m) & (offs_k_dstate[None, :] < dstate),
                other=0.0,
            )
            prev_tile = tl.load(
                prev_ptr
                + offs_n[None, :] * prev_hdim_stride
                + offs_k_dstate[:, None] * prev_dstate_stride,
                mask=(offs_k_dstate[:, None] < dstate) & (offs_n[None, :] < hdim),
                other=0.0,
            ).to(C_ptr.dtype.element_ty)
            acc += tl.dot(C_tile, prev_tile)
        acc *= tl.exp(scale_base)[:, None]

    # Intra-chunk contribution: (cb * decay * dt) @ x, causal in
    # block-relative coordinates (c_off cancels).
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    cb_ptrs = cb_ptr + (
        offs_m[:, None] * stride_cb_csize_m + offs_k[None, :] * stride_cb_csize_k
    )
    x_ptrs = x_ptr + (
        offs_k[:, None] * stride_x_seqlen + offs_n[None, :] * stride_x_hdim
    )
    dt_ptrs = dt_ptr + offs_k * stride_dt_csize
    dA_cumsum_ptrs = dA_cumsum_ptr + offs_k * stride_dA_cs_csize
    if IS_CAUSAL:
        K_MAX = min((pid_m + 1) * BLOCK_SIZE_M, limit_m)
    else:
        K_MAX = limit_m
    # Round the trip count up to whole BLOCK_SIZE_K steps: masks trim the
    # exact bounds, and a sub-block remainder would otherwise be skipped.
    K_MAX = ((K_MAX + BLOCK_SIZE_K - 1) // BLOCK_SIZE_K) * BLOCK_SIZE_K
    for k in range(0, K_MAX, BLOCK_SIZE_K):
        cb = tl.load(
            cb_ptrs,
            mask=(offs_m[:, None] < chunk_size - c_off)
            & (offs_k[None, :] < chunk_size - c_off - k),
            other=0.0,
        ).to(tl.float32)
        dA_cs_k = tl.load(
            dA_cumsum_ptrs,
            mask=offs_k < chunk_size - c_off - k,
            other=0.0,
        ).to(tl.float32)
        cb *= tl.exp(dA_cs_m[:, None] - dA_cs_k[None, :])
        dt_k = tl.load(dt_ptrs, mask=offs_k < chunk_size - c_off - k, other=0.0).to(
            tl.float32
        )
        cb *= dt_k
        if IS_CAUSAL:
            mask = offs_m[:, None] >= k + offs_k[None, :]
            cb = tl.where(mask, cb, 0.0)
        cb = cb.to(x_ptr.dtype.element_ty)
        x = tl.load(
            x_ptrs,
            mask=(offs_k[:, None] < limit_m - k) & (offs_n[None, :] < hdim),
            other=0.0,
        )
        acc += tl.dot(cb, x)
        cb_ptrs += BLOCK_SIZE_K * stride_cb_csize_k
        x_ptrs += BLOCK_SIZE_K * stride_x_seqlen
        dt_ptrs += BLOCK_SIZE_K * stride_dt_csize
        dA_cumsum_ptrs += BLOCK_SIZE_K * stride_dA_cs_csize

    if HAS_D:
        if D_HAS_HDIM:
            D = tl.load(
                D_ptr + pid_h * stride_D_head + offs_n, mask=offs_n < hdim, other=0.0
            ).to(tl.float32)
        else:
            D = tl.load(D_ptr + pid_h * stride_D_head).to(tl.float32)
        x_residual = tl.load(
            x_ptr
            + (offs_m[:, None] * stride_x_seqlen + offs_n[None, :] * stride_x_hdim),
            mask=(offs_m[:, None] < limit_m) & (offs_n[None, :] < hdim),
            other=0.0,
        ).to(tl.float32)
        acc += x_residual * D

    if HAS_Z:
        out_x_ptrs = out_x_ptr + (
            stride_out_x_seqlen * offs_m[:, None] + stride_out_x_hdim * offs_n[None, :]
        )
        tl.store(
            out_x_ptrs,
            acc.to(out_x_ptrs.dtype.element_ty),
            mask=(offs_m[:, None] < limit_m) & (offs_n[None, :] < hdim),
        )

        z_ptrs = z_ptr + (
            stride_z_seqlen * offs_m[:, None] + stride_z_hdim * offs_n[None, :]
        )
        z = tl.load(
            z_ptrs,
            mask=(offs_m[:, None] < limit_m) & (offs_n[None, :] < hdim),
            other=0.0,
        ).to(tl.float32)
        acc *= z * tl.sigmoid(z)

    out_ptrs = out_ptr + (
        stride_out_seqlen * offs_m[:, None] + offs_n[None, :] * stride_out_hdim
    )
    tl.store(
        out_ptrs,
        acc.to(out_ptrs.dtype.element_ty),
        mask=(offs_m[:, None] < limit_m) & (offs_n[None, :] < hdim),
    )


@triton.jit
def _load_previous_states(
    states_ptr,
    initstates_ptr,
    init_row,
    pid_h,
    offs_k,
    offs_n,
    mask,
    dtype: tl.constexpr,
    HAS_INITSTATES: tl.constexpr,
    stride_states_hdim: tl.constexpr,
    stride_states_dstate: tl.constexpr,
    stride_init_states_batch: tl.constexpr,
    stride_init_states_head: tl.constexpr,
    stride_init_states_hdim: tl.constexpr,
    stride_init_states_dstate: tl.constexpr,
):
    if HAS_INITSTATES and init_row >= 0:
        init_ptrs = (
            initstates_ptr
            + init_row * stride_init_states_batch
            + pid_h * stride_init_states_head
            + offs_n[None, :] * stride_init_states_hdim
            + offs_k[:, None] * stride_init_states_dstate
        )
        values = tl.load(init_ptrs, mask=mask, other=0.0).to(dtype)
    else:
        state_ptrs = (
            states_ptr
            + offs_n[None, :] * stride_states_hdim
            + offs_k[:, None] * stride_states_dstate
        )
        values = tl.load(state_ptrs, mask=mask, other=0.0).to(dtype)
    return values


@triton.jit
def _chunk_scan_fwd_kernel(
    # Pointers to matrices
    cb_ptr,
    x_ptr,
    z_ptr,
    out_ptr,
    out_x_ptr,
    dt_ptr,
    dA_cumsum_ptr,
    seq_idx_ptr,
    C_ptr,
    states_ptr,
    D_ptr,
    initstates_ptr,
    chunk_indices_ptr,
    chunk_offsets_ptr,
    chunk_meta_num,
    # Matrix dimensions: batch/seqlen vary per call; the model-side dims
    # are constexpr so tile addresses and masks stay compile-time.
    batch,
    seqlen,
    nheads_ngroups_ratio,
    chunk_size: tl.constexpr,
    hdim: tl.constexpr,
    dstate: tl.constexpr,
    # Strides: constexpr, see the module note on triton-ascend codegen.
    stride_cb_batch: tl.constexpr,
    stride_cb_chunk: tl.constexpr,
    stride_cb_head: tl.constexpr,
    stride_cb_csize_m: tl.constexpr,
    stride_cb_csize_k: tl.constexpr,
    stride_x_batch: tl.constexpr,
    stride_x_seqlen: tl.constexpr,
    stride_x_head: tl.constexpr,
    stride_x_hdim: tl.constexpr,
    stride_z_batch: tl.constexpr,
    stride_z_seqlen: tl.constexpr,
    stride_z_head: tl.constexpr,
    stride_z_hdim: tl.constexpr,
    stride_out_batch: tl.constexpr,
    stride_out_seqlen: tl.constexpr,
    stride_out_head: tl.constexpr,
    stride_out_hdim: tl.constexpr,
    stride_out_x_batch: tl.constexpr,
    stride_out_x_seqlen: tl.constexpr,
    stride_out_x_head: tl.constexpr,
    stride_out_x_hdim: tl.constexpr,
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
    stride_C_batch: tl.constexpr,
    stride_C_seqlen: tl.constexpr,
    stride_C_head: tl.constexpr,
    stride_C_dstate: tl.constexpr,
    stride_states_batch: tl.constexpr,
    stride_states_chunk: tl.constexpr,
    stride_states_head: tl.constexpr,
    stride_states_hdim: tl.constexpr,
    stride_states_dstate: tl.constexpr,
    stride_init_states_batch: tl.constexpr,
    stride_init_states_head: tl.constexpr,
    stride_init_states_hdim: tl.constexpr,
    stride_init_states_dstate: tl.constexpr,
    stride_D_head: tl.constexpr,
    # Meta-parameters
    IS_CAUSAL: tl.constexpr,
    HAS_D: tl.constexpr,
    D_HAS_HDIM: tl.constexpr,
    HAS_Z: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    BLOCK_SIZE_DSTATE: tl.constexpr,
    HAS_INITSTATES: tl.constexpr,
    FULL_CHUNK: tl.constexpr,
    c_base,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    pid_bc = tl.program_id(axis=1).to(tl.int64)
    pid_c = pid_bc // batch
    pid_b = pid_bc - pid_c * batch
    pc = pid_c
    if FULL_CHUNK or not HAS_INITSTATES:
        c_idx = c_base + pid_c
        c_off = 0
    else:
        c_idx = tl.load(chunk_indices_ptr + pc, mask=pc > -1, other=0)
        c_off = tl.load(chunk_offsets_ptr + pc, mask=pc > -1, other=0)

    pid_h = tl.program_id(axis=2)
    num_pid_n = tl.cdiv(hdim, BLOCK_SIZE_N)
    pid_m = tl.program_id(axis=0) // num_pid_n
    pid_n = tl.program_id(axis=0) % num_pid_n

    # Fold the pseudo-chunk offset into the base pointers as a scalar add:
    # every tile address below is then a compile-time pattern in the
    # block-relative coordinates (c_off + relative == absolute).
    cb_ptr += (
        pid_b * stride_cb_batch
        + c_idx * stride_cb_chunk
        + (pid_h // nheads_ngroups_ratio) * stride_cb_head
        + c_off * stride_cb_csize_m
        + c_off * stride_cb_csize_k
    )
    x_ptr += (
        pid_b * stride_x_batch
        + c_idx * chunk_size * stride_x_seqlen
        + c_off * stride_x_seqlen
        + pid_h * stride_x_head
    )
    dt_ptr += (
        pid_b * stride_dt_batch
        + c_idx * stride_dt_chunk
        + c_off * stride_dt_csize
        + pid_h * stride_dt_head
    )
    dA_cumsum_ptr += (
        pid_b * stride_dA_cs_batch
        + c_idx * stride_dA_cs_chunk
        + c_off * stride_dA_cs_csize
        + pid_h * stride_dA_cs_head
    )
    C_ptr += (
        pid_b * stride_C_batch
        + c_idx * chunk_size * stride_C_seqlen
        + c_off * stride_C_seqlen
        + (pid_h // nheads_ngroups_ratio) * stride_C_head
    )
    out_ptr += (
        pid_b * stride_out_batch
        + c_idx * chunk_size * stride_out_seqlen
        + c_off * stride_out_seqlen
        + pid_h * stride_out_head
    )
    if HAS_Z:
        z_ptr += (
            pid_b * stride_z_batch
            + c_idx * chunk_size * stride_z_seqlen
            + c_off * stride_z_seqlen
            + pid_h * stride_z_head
        )
        out_x_ptr += (
            pid_b * stride_out_x_batch
            + c_idx * chunk_size * stride_out_x_seqlen
            + c_off * stride_out_x_seqlen
            + pid_h * stride_out_x_head
        )

    # Block-relative M coordinates: row i of this block is the absolute
    # chunk position c_off + pid_m * BLOCK_SIZE_M + i.
    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    prev_states_ptr = (
        states_ptr
        + pid_b * stride_states_batch
        + c_idx * stride_states_chunk
        + pid_h * stride_states_head
    )
    init_row = tl.full((), -1, tl.int64)

    if FULL_CHUNK:
        chunk_size_limit = chunk_size
    else:
        chunk_size_limit = min(chunk_size, seqlen - c_idx * chunk_size)
    if HAS_SEQ_IDX:
        seq_idx_ptr += (
            pid_b * stride_seq_idx_batch
            + c_idx * chunk_size * stride_seq_idx_seqlen
            + c_off * stride_seq_idx_seqlen
        )
        # - we only need seq_idx_prev to be aligned to chunk boundary
        seq_idx_prev = tl.load(
            seq_idx_ptr - stride_seq_idx_seqlen, mask=c_idx >= 1, other=0
        )

        if HAS_INITSTATES:
            # if there are init states, we only need seq_idx_m to point
            # what is the current seq_idx
            if (pid_m * BLOCK_SIZE_M) < chunk_size_limit - c_off:
                seq_idx_m = tl.load(
                    seq_idx_ptr + (pid_m * BLOCK_SIZE_M) * stride_seq_idx_seqlen,
                )

                # - recall that in ssd_state_passing, for the case c_off == 0
                # i.e., the very first sequence, we made states_ptr hold its
                # initial state, so this edge case is taken care of
                if (
                    (c_off == 0)
                    and (
                        seq_idx_prev != seq_idx_m
                    )  # if a seq is changed exactly on boundary
                    or (c_off > 0)  # implies a new example (pseudo chunk)
                ):
                    init_row = seq_idx_m.to(tl.int64)

    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    # Array-bound masks are in absolute coordinates: the cb/dA rows live in
    # [0, chunk_size) of the physical chunk, i.e. [0, chunk_size - c_off)
    # relative to the base already folded with c_off.
    dA_cs_m = tl.load(
        dA_cumsum_ptr + offs_m * stride_dA_cs_csize,
        mask=offs_m < chunk_size - c_off,
        other=0.0,
    ).to(tl.float32)

    # - handle chunk state limit
    if HAS_INITSTATES:
        # have to split this if otherwise compilation will have problems
        dA_cs_m_boundary = 0.0

        # get the c_idx for the next (logical) chunk
        c_idx_n = tl.load(
            chunk_indices_ptr + (pc + 1),
            mask=pc > -1 and (pc + 1) < chunk_meta_num,
            other=-1,  # to trigger different chunk
        )

        # - there are things to consider
        # A. if c_off > 0 then we need to move the dA_cs boundary to ensure
        #    correct contribution of past states
        # B. if c_off_n < chunk_size_limit, then we need to adjust this so
        #    as not to encroach into the next sequence, where c_off_n is
        #    the offset of the next (logical) chunk.
        if (c_idx == c_idx_n) or c_off > 0:
            # get the next offset
            c_off_n = tl.load(
                chunk_offsets_ptr + (pc + 1),
                mask=pc > -1 and (pc + 1) < chunk_meta_num,
                other=chunk_size,
            )

            # in this case, adjust down the chunk_size_limit
            if c_idx == c_idx_n:
                chunk_size_limit = min(c_off_n, chunk_size_limit)

            # get the cs at the offset boundary
            # - c_off == 0 is a passthrough
            dA_cs_m_boundary = tl.load(
                dA_cumsum_ptr - stride_dA_cs_csize,
                mask=(((c_off - 1) > -1) and ((c_off) < chunk_size)),
                other=0.0,
            ).to(tl.float32)

    if HAS_SEQ_IDX:
        # - handle seq idx when HAS_INITSTATES==False
        if not HAS_INITSTATES:
            seq_idx_m = tl.load(
                seq_idx_ptr + offs_m * stride_seq_idx_seqlen,
                mask=offs_m < chunk_size_limit - c_off,
                other=-1,
            )

    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    # Contribution of the previous (pseudo-)chunk state: C @ prev_states,
    # scaled by the decay from the state's boundary to each M row.
    # The row mask is the only runtime-masked load; dstate is constexpr.
    if FULL_CHUNK:
        limit_m = chunk_size
    else:
        limit_m = chunk_size_limit - c_off
    offs_k_dstate = tl.arange(
        0, BLOCK_SIZE_DSTATE if BLOCK_SIZE_DSTATE <= 128 else BLOCK_SIZE_K
    )
    C_ptrs = C_ptr + (
        offs_m[:, None] * stride_C_seqlen + offs_k_dstate[None, :] * stride_C_dstate
    )

    if HAS_SEQ_IDX:
        if not HAS_INITSTATES:
            # - this is for continuous batching where there is no init
            #   states
            scale_m = tl.where(seq_idx_m == seq_idx_prev, tl.exp(dA_cs_m), 0.0)
        else:
            # - if there is initstates, we will rely on prev_states, no
            #   zeroing required.
            scale_m = tl.exp(dA_cs_m - dA_cs_m_boundary)
    else:
        scale_m = tl.exp(dA_cs_m)
    if BLOCK_SIZE_DSTATE <= 128:
        C = tl.load(
            C_ptrs,
            mask=(offs_m[:, None] < limit_m) & (offs_k_dstate[None, :] < dstate),
            other=0.0,
        )

        prev_states = _load_previous_states(
            prev_states_ptr,
            initstates_ptr,
            init_row,
            pid_h,
            offs_k_dstate,
            offs_n,
            (offs_k_dstate[:, None] < dstate) & (offs_n[None, :] < hdim),
            C_ptr.dtype.element_ty,
            HAS_INITSTATES,
            stride_states_hdim,
            stride_states_dstate,
            stride_init_states_batch,
            stride_init_states_head,
            stride_init_states_hdim,
            stride_init_states_dstate,
        )
        acc = tl.dot(C, prev_states) * scale_m[:, None]
    else:
        for k in range(0, dstate, BLOCK_SIZE_K):
            C = tl.load(
                C_ptrs,
                mask=(offs_m[:, None] < limit_m)
                & (offs_k_dstate[None, :] < dstate - k),
                other=0.0,
            )
            prev_states = _load_previous_states(
                prev_states_ptr,
                initstates_ptr,
                init_row,
                pid_h,
                offs_k_dstate + k,
                offs_n,
                (offs_k_dstate[:, None] < dstate - k) & (offs_n[None, :] < hdim),
                C_ptr.dtype.element_ty,
                HAS_INITSTATES,
                stride_states_hdim,
                stride_states_dstate,
                stride_init_states_batch,
                stride_init_states_head,
                stride_init_states_hdim,
                stride_init_states_dstate,
            )
            acc += tl.dot(C, prev_states)
            C_ptrs += BLOCK_SIZE_K * stride_C_dstate
        acc *= scale_m[:, None]

    # Intra-chunk contribution: (cb * decay * dt) @ x, causal. cb is read
    # from the base already offset by c_off on both axes, so the causal
    # mask reduces to block-relative coordinates.
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    cb_ptrs = cb_ptr + (
        offs_m[:, None] * stride_cb_csize_m + offs_k[None, :] * stride_cb_csize_k
    )
    x_ptrs = x_ptr + (
        offs_k[:, None] * stride_x_seqlen + offs_n[None, :] * stride_x_hdim
    )
    dt_ptrs = dt_ptr + offs_k * stride_dt_csize
    dA_cumsum_ptrs = dA_cumsum_ptr + offs_k * stride_dA_cs_csize
    if (
        IS_CAUSAL
        and not HAS_INITSTATES
        and chunk_size % BLOCK_SIZE_M == 0
        and BLOCK_SIZE_M % BLOCK_SIZE_K == 0
    ):
        # Causal tiles use a fixed trip count. The x, C and output masks
        # still enforce the actual length of a partial physical chunk.
        K_MAX = (pid_m + 1) * BLOCK_SIZE_M
    else:
        # Round the trip count up to whole BLOCK_SIZE_K steps: the loop
        # below masks columns at the exact bounds, and a sub-block
        # remainder (e.g. a one-token pseudo chunk tail) would otherwise
        # be skipped entirely. Non-positive bounds round back to zero
        # (empty loop, masked store).
        K_MAX = (
            chunk_size_limit - c_off
            if not IS_CAUSAL
            else min((pid_m + 1) * BLOCK_SIZE_M, chunk_size_limit - c_off)
        )
        K_MAX = ((K_MAX + BLOCK_SIZE_K - 1) // BLOCK_SIZE_K) * BLOCK_SIZE_K
    for k in range(0, K_MAX, BLOCK_SIZE_K):
        cb = tl.load(
            cb_ptrs,
            mask=(offs_m[:, None] < chunk_size - c_off)
            & (offs_k[None, :] < chunk_size - c_off - k),
            other=0.0,
        ).to(tl.float32)
        dA_cs_k = tl.load(
            dA_cumsum_ptrs, mask=offs_k < chunk_size - c_off - k, other=0.0
        ).to(tl.float32)
        # If there's seq_idx, cb[i, j] was already zeroed for
        # seq_idx[i] != seq_idx[j]; no extra masking needed here.
        cb *= tl.exp(dA_cs_m[:, None] - dA_cs_k[None, :])
        dt_k = tl.load(dt_ptrs, mask=offs_k < chunk_size - c_off - k, other=0.0).to(
            tl.float32
        )
        cb *= dt_k
        if IS_CAUSAL:
            mask = offs_m[:, None] >= k + offs_k[None, :]
            cb = tl.where(mask, cb, 0.0)
        cb = cb.to(x_ptr.dtype.element_ty)
        x = tl.load(
            x_ptrs,
            mask=(offs_k[:, None] < limit_m - k) & (offs_n[None, :] < hdim),
            other=0.0,
        )
        acc += tl.dot(cb, x)
        cb_ptrs += BLOCK_SIZE_K * stride_cb_csize_k
        x_ptrs += BLOCK_SIZE_K * stride_x_seqlen
        dt_ptrs += BLOCK_SIZE_K * stride_dt_csize
        dA_cumsum_ptrs += BLOCK_SIZE_K * stride_dA_cs_csize

    offs_out_m = offs_m
    offs_out_n = offs_n

    if HAS_D:
        if D_HAS_HDIM:
            D = tl.load(
                D_ptr + pid_h * stride_D_head + offs_n, mask=offs_n < hdim, other=0.0
            ).to(tl.float32)
        else:
            D = tl.load(D_ptr + pid_h * stride_D_head).to(tl.float32)
        x_residual = tl.load(
            x_ptr
            + (offs_m[:, None] * stride_x_seqlen + offs_n[None, :] * stride_x_hdim),
            mask=(offs_m[:, None] < limit_m) & (offs_n[None, :] < hdim),
            other=0.0,
        ).to(tl.float32)
        acc += x_residual * D

    if HAS_Z:
        out_x_ptrs = out_x_ptr + (
            stride_out_x_seqlen * offs_out_m[:, None]
            + offs_out_n[None, :] * stride_out_x_hdim
        )
        tl.store(
            out_x_ptrs,
            acc.to(out_x_ptrs.dtype.element_ty),
            mask=(offs_out_m[:, None] < limit_m) & (offs_out_n[None, :] < hdim),
        )

        z_ptrs = z_ptr + (
            stride_z_seqlen * offs_out_m[:, None] + stride_z_hdim * offs_out_n[None, :]
        )
        z = tl.load(
            z_ptrs,
            mask=(offs_out_m[:, None] < limit_m) & (offs_out_n[None, :] < hdim),
            other=0.0,
        ).to(tl.float32)
        acc *= z * tl.sigmoid(z)

    out_ptrs = out_ptr + (
        stride_out_seqlen * offs_out_m[:, None] + offs_out_n[None, :] * stride_out_hdim
    )
    tl.store(
        out_ptrs,
        acc.to(out_ptrs.dtype.element_ty),
        mask=(offs_out_m[:, None] < limit_m) & (offs_out_n[None, :] < hdim),
    )


def _chunk_scan_fwd(
    cb,
    x,
    dt,
    dA_cumsum,
    C,
    states,
    D=None,
    z=None,
    seq_idx=None,
    chunk_indices=None,
    chunk_offsets=None,
    initial_states=None,
    out=None,
    cu_seqlens=None,
    _block_size_m=None,
    _block_size_n=None,
    _block_size_k=None,
    _num_warps=None,
):
    """Chunked scan: inter-chunk C @ prev_state plus intra-chunk cb @ x.

    Follows the SGLang Triton baseline convention step 5 of the SSD
    prefill: writes ``out`` [batch, seqlen, nheads, headdim] in place and
    returns the pre-gate accumulator ``out_x`` when ``z`` is given.
    Packed rows are described by ``seq_idx``; pseudo chunks
    (``chunk_indices``/``chunk_offsets``) switch the previous state to the
    matching ``initial_states`` row at request boundaries.
    """
    batch, seqlen, nheads, headdim = x.shape
    _, _, nchunks, chunk_size = dt.shape
    _, _, ngroups, dstate = C.shape
    out_x = torch.empty_like(x) if z is not None else None
    out_x_strides = out_x.stride() if out_x is not None else (0, 0, 0, 0)

    if _block_size_m is not None:
        BLOCK_M, BLOCK_N, BLOCK_K = _block_size_m, _block_size_n, _block_size_k
    else:
        # Hand-tuned on Ascend A3 for Nemotron (chunk 128/256, headdim
        # 64/80, dstate 128): M follows chunk positions, N the headdim.
        # N=64 tiles overflow the 192KB Unified Buffer once BiSheng
        # multi-buffers the fp32 accumulator and the cb decay block;
        # N=32 fits.
        BLOCK_M, BLOCK_N, BLOCK_K = 128, 32, 64
    num_warps = _num_warps if _num_warps is not None else 4

    z_strides = (
        (z.stride(0), z.stride(1), z.stride(2), z.stride(3))
        if z is not None
        else (0, 0, 0, 0)
    )

    def launch(
        n_prog,
        full,
        c_base,
        chunk_meta_num,
        seq_t,
        init_t,
        has_init,
        *,
        tokens=chunk_size,
    ):
        def grid(META):
            return (
                triton.cdiv(tokens, META["BLOCK_SIZE_M"])
                * triton.cdiv(headdim, META["BLOCK_SIZE_N"]),
                n_prog,
                nheads,
            )

        _chunk_scan_fwd_kernel[grid](
            cb,
            x,
            z,
            out,
            out_x,
            dt,
            dA_cumsum,
            seq_t,
            C,
            states,
            D,
            init_t,
            chunk_indices,
            chunk_offsets,
            chunk_meta_num,
            batch,
            seqlen,
            nheads // ngroups,
            chunk_size,
            headdim,
            dstate,
            cb.stride(0),
            cb.stride(1),
            cb.stride(2),
            cb.stride(3),
            cb.stride(4),
            x.stride(0),
            x.stride(1),
            x.stride(2),
            x.stride(3),
            z_strides[0],
            z_strides[1],
            z_strides[2],
            z_strides[3],
            out.stride(0),
            out.stride(1),
            out.stride(2),
            out.stride(3),
            *out_x_strides,
            dt.stride(0),
            dt.stride(2),
            dt.stride(1),
            dt.stride(3),
            dA_cumsum.stride(0),
            dA_cumsum.stride(2),
            dA_cumsum.stride(1),
            dA_cumsum.stride(3),
            *((seq_t.stride(0), seq_t.stride(1)) if seq_t is not None else (0, 0)),
            C.stride(0),
            C.stride(1),
            C.stride(2),
            C.stride(3),
            states.stride(0),
            states.stride(1),
            states.stride(2),
            states.stride(3),
            states.stride(4),
            *(
                (
                    init_t.stride(0),
                    init_t.stride(1),
                    init_t.stride(2),
                    init_t.stride(3),
                )
                if init_t is not None
                else (0, 0, 0, 0)
            ),
            D.stride(0) if D is not None else 0,
            True,
            D is not None,
            D.dim() == 2 if D is not None else True,
            BLOCK_SIZE_DSTATE=max(triton.next_power_of_2(dstate), 16),
            HAS_Z=z is not None,
            HAS_SEQ_IDX=seq_t is not None,
            HAS_INITSTATES=has_init,
            FULL_CHUNK=full,
            c_base=c_base,
            BLOCK_SIZE_M=BLOCK_M,
            BLOCK_SIZE_N=BLOCK_N,
            BLOCK_SIZE_K=BLOCK_K,
            num_warps=num_warps,
        )

    def launch_param(n_prog, c_base, c_off, limit, init_row, prev_state, prev_init):
        def grid(META):
            return (
                triton.cdiv(limit, META["BLOCK_SIZE_M"])
                * triton.cdiv(headdim, META["BLOCK_SIZE_N"]),
                n_prog,
                nheads,
            )

        _chunk_scan_param_kernel[grid](
            cb,
            x,
            z,
            out,
            out_x,
            dt,
            dA_cumsum,
            C,
            states,
            D,
            initial_states,
            c_base,
            c_off,
            limit,
            init_row,
            batch,
            seqlen,
            nheads // ngroups,
            chunk_size,
            headdim,
            dstate,
            cb.stride(0),
            cb.stride(1),
            cb.stride(2),
            cb.stride(3),
            cb.stride(4),
            x.stride(0),
            x.stride(1),
            x.stride(2),
            x.stride(3),
            z_strides[0],
            z_strides[1],
            z_strides[2],
            z_strides[3],
            out.stride(0),
            out.stride(1),
            out.stride(2),
            out.stride(3),
            *out_x_strides,
            dt.stride(0),
            dt.stride(2),
            dt.stride(1),
            dt.stride(3),
            dA_cumsum.stride(0),
            dA_cumsum.stride(2),
            dA_cumsum.stride(1),
            dA_cumsum.stride(3),
            C.stride(0),
            C.stride(1),
            C.stride(2),
            C.stride(3),
            states.stride(0),
            states.stride(1),
            states.stride(2),
            states.stride(3),
            states.stride(4),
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
            D.stride(0) if D is not None else 0,
            True,
            D is not None,
            D.dim() == 2 if D is not None else True,
            HAS_Z=z is not None,
            PREV_STATE=prev_state,
            PREV_INIT=prev_init,
            BLOCK_SIZE_DSTATE=max(triton.next_power_of_2(dstate), 16),
            BLOCK_SIZE_M=BLOCK_M,
            BLOCK_SIZE_N=BLOCK_N,
            BLOCK_SIZE_K=BLOCK_K,
            num_warps=num_warps,
        )

    with torch.get_device_module(x.device).device(x.device.index):
        if chunk_offsets is not None and batch == 1 and cu_seqlens is not None:
            # Packed prefill: classify the pseudo chunks on the host (one
            # small D2H of the metadata; the prefill path runs eagerly,
            # outside NPU graphs) and drive the parameterized kernel for
            # every block. Request-bound values (offsets, limits, initial
            # rows, decay boundaries) enter as plain int arguments, which
            # unlike tensor loads and branches keep triton-ascend codegen
            # at dot throughput; only one scalar dA load per warm request
            # head remains.
            chunk_indices_host = chunk_indices.tolist()
            chunk_offsets_host = chunk_offsets.tolist()
            request_rows = packed_request_start_rows(cu_seqlens)
            n_pseudo = len(chunk_indices_host)
            full_cs, boundary_pcs = [], []
            for pc in range(n_pseudo):
                c_idx_pc = int(chunk_indices_host[pc])
                c_off_pc = int(chunk_offsets_host[pc])
                start_abs = c_idx_pc * chunk_size + c_off_pc
                if pc + 1 < n_pseudo:
                    end_abs = int(chunk_indices_host[pc + 1]) * chunk_size + int(
                        chunk_offsets_host[pc + 1]
                    )
                else:
                    end_abs = seqlen
                if (
                    c_off_pc == 0
                    and end_abs - start_abs == chunk_size
                    and start_abs not in request_rows
                ):
                    full_cs.append(c_idx_pc)
                else:
                    boundary_pcs.append((c_idx_pc, c_off_pc, end_abs - start_abs))
            # Interior full chunks run in consecutive segments sharing the
            # chunk-entry states.
            segments = []
            for c in full_cs:
                if segments and segments[-1][1] == c:
                    segments[-1] = (segments[-1][0], c + 1)
                else:
                    segments.append((c, c + 1))
            for c_lo, c_hi in segments:
                launch_param(
                    n_prog=c_hi - c_lo,
                    c_base=c_lo,
                    c_off=0,
                    limit=chunk_size,
                    init_row=0,
                    prev_state=True,
                    prev_init=False,
                )
            # Boundary blocks: one launch each, with the host-known request
            # role. A request head takes the initial state (warm) or no
            # inter-chunk term at all (cold); interior/tail blocks take
            # the passing stage's chunk-entry state.
            for c_idx_pc, c_off_pc, length in boundary_pcs:
                start_abs = c_idx_pc * chunk_size + c_off_pc
                request_row = request_rows.get(start_abs)
                if request_row is not None:
                    if initial_states is None:
                        launch_param(
                            n_prog=1,
                            c_base=c_idx_pc,
                            c_off=c_off_pc,
                            limit=length,
                            init_row=0,
                            prev_state=False,
                            prev_init=False,
                        )
                    else:
                        launch_param(
                            n_prog=1,
                            c_base=c_idx_pc,
                            c_off=c_off_pc,
                            limit=length,
                            init_row=request_row,
                            prev_state=False,
                            prev_init=True,
                        )
                else:
                    launch_param(
                        n_prog=1,
                        c_base=c_idx_pc,
                        c_off=c_off_pc,
                        limit=length,
                        init_row=0,
                        prev_state=True,
                        prev_init=False,
                    )
        elif (
            initial_states is None
            and chunk_size % BLOCK_M == 0
            and BLOCK_M % BLOCK_K == 0
        ):
            # Full physical chunks use fixed dot and load bounds. Keep the
            # seq_idx mask because request boundaries can fall inside them.
            full_chunks, tail = divmod(seqlen, chunk_size)
            if full_chunks:
                launch(batch * full_chunks, True, 0, 0, seq_idx, None, False)
            if tail:
                launch(
                    batch,
                    False,
                    full_chunks,
                    0,
                    seq_idx,
                    None,
                    False,
                    tokens=tail,
                )
        else:
            launch(
                n_prog=(
                    len(chunk_offsets)
                    if initial_states is not None
                    else batch * nchunks
                ),
                full=False,
                c_base=0,
                chunk_meta_num=(len(chunk_indices) if chunk_indices is not None else 0),
                seq_t=seq_idx,
                init_t=initial_states,
                has_init=initial_states is not None,
            )
    return out_x
