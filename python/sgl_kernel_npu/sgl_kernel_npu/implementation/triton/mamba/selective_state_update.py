# Adapted from: https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/ops/mamba/triton_ops/mamba_ssm.py
# SPDX-License-Identifier: Apache-2.0

# Copyright (c) 2024, Tri Dao, Albert Gu.
# Ascend adaptation for sgl-kernel-npu:
# * The CUDA-only stochastic rounding (inline PTX cvt.rs), PDL/GDC launch
#   hooks and the EAGLE tree-attention parent-state reload are not part of
#   this port. The linear-draft MTP path used by Nemotron needs none of
#   them; tree drafts fall back to the SGLang Triton backend at the
#   adapter level.

import torch
import triton
import triton.language as tl


@triton.jit
def _softplus(dt):
    return tl.where(dt <= 20.0, tl.log(1.0 + tl.exp(tl.minimum(dt, 20.0))), dt)


@triton.heuristics({"HAS_DT_BIAS": lambda args: args["dt_bias_ptr"] is not None})
@triton.heuristics({"HAS_D": lambda args: args["D_ptr"] is not None})
@triton.heuristics({"HAS_Z": lambda args: args["z_ptr"] is not None})
@triton.heuristics(
    {
        "HAS_STATE_BATCH_INDICES": lambda args: (
            args["state_batch_indices_ptr"] is not None
        )
    }
)
@triton.heuristics(
    {"BLOCK_SIZE_DSTATE": lambda args: triton.next_power_of_2(args["dstate"])}
)
@triton.heuristics(
    {
        "CACHE_INTERMEDIATE_STATES": lambda args: (
            args["intermediate_states_ptr"] is not None
        )
    }
)
@triton.heuristics(
    {
        "HAS_INTERMEDIATE_STATE_INDICES": lambda args: (
            args["intermediate_state_indices_ptr"] is not None
        )
    }
)
@triton.jit
def _selective_scan_update_kernel(
    # Pointers to matrices
    state_ptr,
    x_ptr,
    dt_ptr,
    dt_bias_ptr,
    A_ptr,
    B_ptr,
    C_ptr,
    D_ptr,
    z_ptr,
    out_ptr,
    state_batch_indices_ptr,
    pad_slot_id,
    intermediate_states_ptr,
    cache_steps,
    intermediate_state_indices_ptr,
    # Matrix dimensions
    T,
    nheads,
    dim,
    dstate,
    nheads_ngroups_ratio,
    # Outer strides are runtime parameters; inner strides retain specialization.
    stride_state_batch,
    stride_state_head,
    stride_state_dim: tl.constexpr,
    stride_state_dstate: tl.constexpr,
    stride_x_batch,
    stride_x_T,
    stride_x_head,
    stride_x_dim: tl.constexpr,
    stride_dt_batch,
    stride_dt_T,
    stride_dt_head,
    stride_dt_dim: tl.constexpr,
    stride_dt_bias_head,
    stride_dt_bias_dim: tl.constexpr,
    stride_A_head,
    stride_A_dim: tl.constexpr,
    stride_A_dstate: tl.constexpr,
    stride_B_batch,
    stride_B_T,
    stride_B_group,
    stride_B_dstate: tl.constexpr,
    stride_C_batch,
    stride_C_T,
    stride_C_group,
    stride_C_dstate: tl.constexpr,
    stride_D_head,
    stride_D_dim: tl.constexpr,
    stride_z_batch,
    stride_z_T,
    stride_z_head,
    stride_z_dim: tl.constexpr,
    stride_out_batch,
    stride_out_T,
    stride_out_head,
    stride_out_dim: tl.constexpr,
    stride_state_indices: tl.constexpr,
    stride_cache_indices: tl.constexpr,
    # Meta-parameters
    DT_SOFTPLUS: tl.constexpr,
    TIE_HDIM: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    HAS_DT_BIAS: tl.constexpr,
    HAS_D: tl.constexpr,
    HAS_Z: tl.constexpr,
    HAS_STATE_BATCH_INDICES: tl.constexpr,
    DISABLE_STATE_UPDATE: tl.constexpr,
    CACHE_INTERMEDIATE_STATES: tl.constexpr,
    HAS_INTERMEDIATE_STATE_INDICES: tl.constexpr,
    BLOCK_SIZE_DSTATE: tl.constexpr,
):
    pid_m = tl.program_id(axis=0)
    pid_b = tl.program_id(axis=1).to(tl.int64)
    pid_h = tl.program_id(axis=2).to(tl.int64)

    # If HAS_STATE_BATCH_INDICES is true, then the ssm state's batch coordinate
    # is taken from the state_batch_indices_ptr. Otherwise, the state coordinate
    # is the same as the batch id.
    if HAS_STATE_BATCH_INDICES:
        state_batch_idx = tl.load(
            state_batch_indices_ptr + pid_b * stride_state_indices
        ).to(tl.int64)
        valid_state_slot = state_batch_idx != pad_slot_id
        state_row = tl.where(valid_state_slot, state_batch_idx, 0)
        state_ptr += state_row * stride_state_batch + pid_h * stride_state_head
    else:
        state_ptr += pid_b * stride_state_batch + pid_h * stride_state_head

    x_ptr += pid_b * stride_x_batch + pid_h * stride_x_head
    dt_ptr += pid_b * stride_dt_batch + pid_h * stride_dt_head
    if HAS_DT_BIAS:
        dt_bias_ptr += pid_h * stride_dt_bias_head
    A_ptr += pid_h * stride_A_head
    B_ptr += pid_b * stride_B_batch + (pid_h // nheads_ngroups_ratio) * stride_B_group
    C_ptr += pid_b * stride_C_batch + (pid_h // nheads_ngroups_ratio) * stride_C_group
    if HAS_Z:
        z_ptr += pid_b * stride_z_batch + pid_h * stride_z_head
    out_ptr += pid_b * stride_out_batch + pid_h * stride_out_head

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = tl.arange(0, BLOCK_SIZE_DSTATE)
    state_ptrs = state_ptr + (
        offs_m[:, None] * stride_state_dim + offs_n[None, :] * stride_state_dstate
    )

    mask = (offs_m[:, None] < dim) & (offs_n[None, :] < dstate)
    if HAS_STATE_BATCH_INDICES:
        mask &= valid_state_slot
    state = tl.load(state_ptrs, mask=mask, other=0.0).to(tl.float32)

    if HAS_DT_BIAS:
        if TIE_HDIM:
            dt_bias = tl.load(dt_bias_ptr).to(tl.float32)
        else:
            dt_bias = tl.load(
                dt_bias_ptr + offs_m * stride_dt_bias_dim, mask=offs_m < dim, other=0.0
            ).to(tl.float32)
    if HAS_D:
        D = tl.load(
            D_ptr + pid_h * stride_D_head + offs_m * stride_D_dim,
            mask=offs_m < dim,
            other=0.0,
        ).to(tl.float32)
    if TIE_HDIM:
        A_scalar = tl.load(A_ptr).to(tl.float32)
    else:
        A_ptrs = (
            A_ptr + offs_m[:, None] * stride_A_dim + offs_n[None, :] * stride_A_dstate
        )

    if CACHE_INTERMEDIATE_STATES and HAS_STATE_BATCH_INDICES:
        if HAS_INTERMEDIATE_STATE_INDICES:
            cache_idx = tl.load(
                intermediate_state_indices_ptr + pid_b * stride_cache_indices
            ).to(tl.int64)
        else:
            cache_idx = state_batch_idx

    current_step_idx = 0
    for _ in range(T):
        x_ptrs = x_ptr + offs_m * stride_x_dim
        dt_ptrs = dt_ptr + offs_m * stride_dt_dim
        B_ptrs = B_ptr + offs_n * stride_B_dstate
        C_ptrs = C_ptr + offs_n * stride_C_dstate
        if HAS_Z:
            z_ptrs = z_ptr + offs_m * stride_z_dim
        out_ptrs = out_ptr + offs_m * stride_out_dim

        x = tl.load(x_ptrs, mask=offs_m < dim, other=0.0).to(tl.float32)
        if not TIE_HDIM:
            dt = tl.load(dt_ptrs, mask=offs_m < dim, other=0.0).to(tl.float32)
            if HAS_DT_BIAS:
                dt += dt_bias
            if DT_SOFTPLUS:
                dt = _softplus(dt)
            A = tl.load(
                A_ptrs,
                mask=(offs_m[:, None] < dim) & (offs_n[None, :] < dstate),
                other=0.0,
            ).to(tl.float32)
            dA = tl.exp(A * dt[:, None])
        else:
            dt = tl.load(dt_ptr).to(tl.float32)
            if HAS_DT_BIAS:
                dt += dt_bias
            if DT_SOFTPLUS:
                dt = _softplus(dt)
            dA = tl.exp(A_scalar * dt)

        B = tl.load(B_ptrs, mask=offs_n < dstate, other=0.0).to(tl.float32)
        C = tl.load(C_ptrs, mask=offs_n < dstate, other=0.0).to(tl.float32)
        if HAS_Z:
            z = tl.load(z_ptrs, mask=offs_m < dim, other=0.0).to(tl.float32)

        dB = B[None, :] * dt[:, None] if not TIE_HDIM else B * dt
        state = state * dA + dB * x[:, None]

        if CACHE_INTERMEDIATE_STATES and HAS_STATE_BATCH_INDICES:
            if valid_state_slot:
                # Contiguous [slots, cache_steps, nheads, dim, dstate].
                cache_ptrs = intermediate_states_ptr + (
                    ((cache_idx * cache_steps + current_step_idx) * nheads + pid_h)
                    * dim
                    * dstate
                    + offs_m[:, None] * dstate
                    + offs_n[None, :]
                )
                cache_mask = (offs_m[:, None] < dim) & (offs_n[None, :] < dstate)
                tl.store(
                    cache_ptrs,
                    state.to(cache_ptrs.dtype.element_ty),
                    mask=cache_mask,
                )

        out = tl.sum(state * C[None, :], axis=1)
        if HAS_D:
            out += x * D
        if HAS_Z:
            out *= z * tl.sigmoid(z)
        tl.store(out_ptrs, out.to(out_ptrs.dtype.element_ty), mask=offs_m < dim)

        current_step_idx += 1

        x_ptr += stride_x_T
        dt_ptr += stride_dt_T
        B_ptr += stride_B_T
        C_ptr += stride_C_T
        out_ptr += stride_out_T
        if HAS_Z:
            z_ptr += stride_z_T

    if not DISABLE_STATE_UPDATE:
        state_to_store = state.to(state_ptrs.dtype.element_ty)
        tl.store(state_ptrs, state_to_store, mask=mask)


def selective_state_update(
    state,
    x,
    dt,
    A,
    B,
    C,
    D=None,
    z=None,
    dt_bias=None,
    dt_softplus=False,
    state_batch_indices=None,
    pad_slot_id=-1,
    out=None,
    disable_state_update=False,
    intermediate_states_buffer=None,
    cache_steps=None,
    intermediate_state_indices=None,
):
    """Triton-Ascend selective state update.

    All tensors are 4-D normalized by the public operator before reaching this
    implementation: state [slots, nheads, dim, dstate], x/dt/z/out
    [batch, T, nheads, dim], A [nheads, dim, dstate] (possibly zero-stride),
    B/C [batch, T, ngroups, dstate], D/dt_bias [nheads, dim] (possibly
    zero-stride). FP32 arithmetic on device; outputs and the persistent state
    are written back in their own dtypes.

    """
    _, nheads, dim, dstate = state.shape
    batch, T, _, _ = x.shape
    ngroups = B.shape[2]

    def grid(META):
        return (triton.cdiv(dim, META["BLOCK_SIZE_M"]), batch, nheads)

    z_strides = (
        (z.stride(0), z.stride(1), z.stride(2), z.stride(3))
        if z is not None
        else (0, 0, 0, 0)
    )
    block_dstate = triton.next_power_of_2(dstate)
    BLOCK_SIZE_M = max(1, min(32, 2048 // block_dstate))
    num_warps = 4
    tie_hdim = (
        A.stride(-1) == 0
        and A.stride(-2) == 0
        and dt.stride(-1) == 0
        and (dt_bias is None or dt_bias.stride(-1) == 0)
    )

    with torch.get_device_module(x.device).device(x.device.index):
        _selective_scan_update_kernel[grid](
            state,
            x,
            dt,
            dt_bias,
            A,
            B,
            C,
            D,
            z,
            out,
            state_batch_indices,
            pad_slot_id,
            intermediate_states_buffer,
            cache_steps if cache_steps is not None else 0,
            intermediate_state_indices,
            T,
            nheads,
            dim,
            dstate,
            nheads // ngroups,
            state.stride(0),
            state.stride(1),
            state.stride(2),
            state.stride(3),
            x.stride(0),
            x.stride(1),
            x.stride(2),
            x.stride(3),
            dt.stride(0),
            dt.stride(1),
            dt.stride(2),
            dt.stride(3),
            *(dt_bias.stride() if dt_bias is not None else (0, 0)),
            A.stride(0),
            A.stride(1),
            A.stride(2),
            B.stride(0),
            B.stride(1),
            B.stride(2),
            B.stride(3),
            C.stride(0),
            C.stride(1),
            C.stride(2),
            C.stride(3),
            *(D.stride() if D is not None else (0, 0)),
            z_strides[0],
            z_strides[1],
            z_strides[2],
            z_strides[3],
            out.stride(0),
            out.stride(1),
            out.stride(2),
            out.stride(3),
            state_batch_indices.stride(0) if state_batch_indices is not None else 0,
            (
                intermediate_state_indices.stride(0)
                if intermediate_state_indices is not None
                else 0
            ),
            dt_softplus,
            tie_hdim,
            BLOCK_SIZE_M,
            DISABLE_STATE_UPDATE=disable_state_update,
            num_warps=num_warps,
        )
