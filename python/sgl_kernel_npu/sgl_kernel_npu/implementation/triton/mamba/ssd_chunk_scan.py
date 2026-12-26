# Adapted from: https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/ops/mamba/triton_ops/ssd_chunk_scan.py
# SPDX-License-Identifier: Apache-2.0

# Copyright (c) 2024, Tri Dao, Albert Gu.

import torch
import triton
import triton.language as tl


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
    stride_init_states_batch,
    stride_init_states_head,
    stride_init_states_hdim: tl.constexpr,
    stride_init_states_dstate: tl.constexpr,
):
    # Keep the constexpr guard separate so Triton 3.2 prunes initstates_ptr=None.
    if HAS_INITSTATES:
        if init_row >= 0:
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
    batch,
    seqlen,
    nheads_ngroups_ratio,
    chunk_size,
    hdim,
    dstate,
    stride_cb_batch,
    stride_cb_chunk,
    stride_cb_head,
    stride_cb_csize_m: tl.constexpr,
    stride_cb_csize_k: tl.constexpr,
    stride_x_batch,
    stride_x_seqlen,
    stride_x_head,
    stride_x_hdim: tl.constexpr,
    stride_z_batch,
    stride_z_seqlen,
    stride_z_head,
    stride_z_hdim: tl.constexpr,
    stride_out_batch,
    stride_out_seqlen,
    stride_out_head,
    stride_out_hdim: tl.constexpr,
    stride_out_x_batch,
    stride_out_x_seqlen,
    stride_out_x_head,
    stride_out_x_hdim: tl.constexpr,
    stride_dt_batch,
    stride_dt_chunk,
    stride_dt_head,
    stride_dt_csize: tl.constexpr,
    stride_dA_cs_batch,
    stride_dA_cs_chunk,
    stride_dA_cs_head,
    stride_dA_cs_csize: tl.constexpr,
    stride_seq_idx_batch,
    stride_seq_idx_seqlen,
    stride_C_batch,
    stride_C_seqlen,
    stride_C_head,
    stride_C_dstate: tl.constexpr,
    stride_states_batch,
    stride_states_chunk,
    stride_states_head,
    stride_states_hdim: tl.constexpr,
    stride_states_dstate: tl.constexpr,
    stride_init_states_batch,
    stride_init_states_head,
    stride_init_states_hdim: tl.constexpr,
    stride_init_states_dstate: tl.constexpr,
    stride_D_head,
    HAS_D: tl.constexpr,
    D_HAS_HDIM: tl.constexpr,
    HAS_Z: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    HAS_INITSTATES: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    STATE_TILE_K: tl.constexpr,
):
    pid_bc = tl.program_id(axis=1).to(tl.int64)
    pid_c = pid_bc // batch
    pid_b = pid_bc - pid_c * batch
    # batch == 1 is enforced by the wrapper when initial_states is set.
    pc = pid_bc
    if not HAS_INITSTATES:
        c_idx = pid_c
        c_off = tl.full((), 0, tl.int64)
    else:
        c_idx = tl.load(chunk_indices_ptr + pc)
        c_off = tl.load(chunk_offsets_ptr + pc)

    pid_h = tl.program_id(axis=2).to(tl.int64)
    num_pid_n = tl.cdiv(hdim, BLOCK_SIZE_N)
    pid_m = tl.program_id(axis=0) // num_pid_n
    pid_n = tl.program_id(axis=0) % num_pid_n

    chunk_address = c_idx.to(tl.int64)
    offset_address = c_off.to(tl.int64)

    # Rebase pointers to the pseudo-chunk start.
    cb_ptr += (
        pid_b * stride_cb_batch
        + chunk_address * stride_cb_chunk
        + (pid_h // nheads_ngroups_ratio) * stride_cb_head
        + offset_address * stride_cb_csize_m
        + offset_address * stride_cb_csize_k
    )
    x_ptr += (
        pid_b * stride_x_batch
        + chunk_address * chunk_size * stride_x_seqlen
        + offset_address * stride_x_seqlen
        + pid_h * stride_x_head
    )
    dt_ptr += (
        pid_b * stride_dt_batch
        + chunk_address * stride_dt_chunk
        + offset_address * stride_dt_csize
        + pid_h * stride_dt_head
    )
    dA_cumsum_ptr += (
        pid_b * stride_dA_cs_batch
        + chunk_address * stride_dA_cs_chunk
        + offset_address * stride_dA_cs_csize
        + pid_h * stride_dA_cs_head
    )
    C_ptr += (
        pid_b * stride_C_batch
        + chunk_address * chunk_size * stride_C_seqlen
        + offset_address * stride_C_seqlen
        + (pid_h // nheads_ngroups_ratio) * stride_C_head
    )
    out_ptr += (
        pid_b * stride_out_batch
        + chunk_address * chunk_size * stride_out_seqlen
        + offset_address * stride_out_seqlen
        + pid_h * stride_out_head
    )
    if HAS_Z:
        z_ptr += (
            pid_b * stride_z_batch
            + chunk_address * chunk_size * stride_z_seqlen
            + offset_address * stride_z_seqlen
            + pid_h * stride_z_head
        )
        out_x_ptr += (
            pid_b * stride_out_x_batch
            + chunk_address * chunk_size * stride_out_x_seqlen
            + offset_address * stride_out_x_seqlen
            + pid_h * stride_out_x_head
        )

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    prev_states_ptr = (
        states_ptr
        + pid_b * stride_states_batch
        + chunk_address * stride_states_chunk
        + pid_h * stride_states_head
    )
    init_row = tl.full((), -1, tl.int64)

    chunk_size_limit = min(chunk_size, seqlen - c_idx * chunk_size)
    if HAS_SEQ_IDX:
        seq_idx_ptr += (
            pid_b * stride_seq_idx_batch
            + chunk_address * chunk_size * stride_seq_idx_seqlen
            + offset_address * stride_seq_idx_seqlen
        )
        seq_idx_prev = tl.load(
            seq_idx_ptr - stride_seq_idx_seqlen, mask=c_idx >= 1, other=0
        )

    if HAS_INITSTATES:
        dA_cs_m_boundary = 0.0

        c_idx_n = tl.load(
            chunk_indices_ptr + (pc + 1),
            mask=(pc + 1) < chunk_meta_num,
            other=-1,
        )

        # Clamp at the next request and subtract decay before this one.
        if (c_idx == c_idx_n) or c_off > 0:
            c_off_n = tl.load(
                chunk_offsets_ptr + (pc + 1),
                mask=(pc + 1) < chunk_meta_num,
                other=chunk_size,
            )

            if c_idx == c_idx_n:
                chunk_size_limit = min(c_off_n, chunk_size_limit)

            dA_cs_m_boundary = tl.load(
                dA_cumsum_ptr - stride_dA_cs_csize,
                mask=c_off > 0,
                other=0.0,
            ).to(tl.float32)

    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    dA_cs_m = tl.load(
        dA_cumsum_ptr + offs_m * stride_dA_cs_csize,
        mask=offs_m < chunk_size_limit - c_off,
        other=0.0,
    ).to(tl.float32)

    if HAS_SEQ_IDX:
        if HAS_INITSTATES:
            if pid_m * BLOCK_SIZE_M < chunk_size_limit - c_off:
                seq_idx_start = tl.load(seq_idx_ptr)
                # State passing supplies the first request's initial state.
                if (c_off > 0) | (seq_idx_prev != seq_idx_start):
                    init_row = seq_idx_start.to(tl.int64)
        else:
            seq_idx_m = tl.load(
                seq_idx_ptr + offs_m * stride_seq_idx_seqlen,
                mask=offs_m < chunk_size_limit - c_off,
                other=-1,
            )

    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    limit_m = chunk_size_limit - c_off
    offs_k_dstate = tl.arange(0, STATE_TILE_K)
    C_ptrs = C_ptr + (
        offs_m[:, None] * stride_C_seqlen + offs_k_dstate[None, :] * stride_C_dstate
    )

    if HAS_SEQ_IDX:
        if not HAS_INITSTATES:
            scale_m = tl.where(seq_idx_m == seq_idx_prev, tl.exp(dA_cs_m), 0.0)
        else:
            scale_m = tl.exp(dA_cs_m - dA_cs_m_boundary)
    else:
        scale_m = tl.exp(dA_cs_m)
    for k in range(0, dstate, STATE_TILE_K):
        C = tl.load(
            C_ptrs,
            mask=(offs_m[:, None] < limit_m) & (offs_k_dstate[None, :] < dstate - k),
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
        C_ptrs += STATE_TILE_K * stride_C_dstate
    acc *= scale_m[:, None]

    offs_k = tl.arange(0, BLOCK_SIZE_K)
    cb_ptrs = cb_ptr + (
        offs_m[:, None] * stride_cb_csize_m + offs_k[None, :] * stride_cb_csize_k
    )
    x_ptrs = x_ptr + (
        offs_k[:, None] * stride_x_seqlen + offs_n[None, :] * stride_x_hdim
    )
    dt_ptrs = dt_ptr + offs_k * stride_dt_csize
    dA_cumsum_ptrs = dA_cumsum_ptr + offs_k * stride_dA_cs_csize
    # Cold chunks start at offset zero; masked loads handle partial tails.
    # Keeping the loop bound independent of seqlen avoids a slow dynamic loop.
    if not HAS_INITSTATES:
        K_MAX = (
            tl.cdiv(min((pid_m + 1) * BLOCK_SIZE_M, chunk_size), BLOCK_SIZE_K)
            * BLOCK_SIZE_K
        )
    else:
        K_MAX = (
            tl.cdiv(
                min((pid_m + 1) * BLOCK_SIZE_M, chunk_size_limit - c_off), BLOCK_SIZE_K
            )
            * BLOCK_SIZE_K
        )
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
        # BMM has already masked cross-request pairs.
        cb *= tl.exp(dA_cs_m[:, None] - dA_cs_k[None, :])
        dt_k = tl.load(dt_ptrs, mask=offs_k < chunk_size - c_off - k, other=0.0).to(
            tl.float32
        )
        cb *= dt_k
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
            stride_out_x_seqlen * offs_m[:, None] + offs_n[None, :] * stride_out_x_hdim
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
    if out.numel() == 0:
        return out_x
    out_x_strides = out_x.stride() if out_x is not None else (0, 0, 0, 0)

    BLOCK_M, BLOCK_K, num_warps = 128, 64, 4
    # Use wider output tiles to reduce repeated loads and program count.
    BLOCK_N = min(64, max(32, triton.next_power_of_2(headdim)))

    z_strides = (
        (z.stride(0), z.stride(1), z.stride(2), z.stride(3))
        if z is not None
        else (0, 0, 0, 0)
    )

    def grid(META):
        return (
            triton.cdiv(chunk_size, META["BLOCK_SIZE_M"])
            * triton.cdiv(headdim, META["BLOCK_SIZE_N"]),
            len(chunk_offsets) if initial_states is not None else batch * nchunks,
            nheads,
        )

    with torch.get_device_module(x.device).device(x.device.index):
        _chunk_scan_fwd_kernel[grid](
            cb,
            x,
            z,
            out,
            out_x,
            dt,
            dA_cumsum,
            seq_idx,
            C,
            states,
            D,
            initial_states,
            chunk_indices,
            chunk_offsets,
            len(chunk_indices) if chunk_indices is not None else 0,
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
            *(
                (seq_idx.stride(0), seq_idx.stride(1))
                if seq_idx is not None
                else (0, 0)
            ),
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
            D is not None,
            D.dim() == 2 if D is not None else True,
            HAS_Z=z is not None,
            HAS_SEQ_IDX=seq_idx is not None,
            HAS_INITSTATES=initial_states is not None,
            BLOCK_SIZE_M=BLOCK_M,
            BLOCK_SIZE_N=BLOCK_N,
            BLOCK_SIZE_K=BLOCK_K,
            STATE_TILE_K=min(128, max(16, triton.next_power_of_2(dstate))),
            num_warps=num_warps,
        )

    return out_x
