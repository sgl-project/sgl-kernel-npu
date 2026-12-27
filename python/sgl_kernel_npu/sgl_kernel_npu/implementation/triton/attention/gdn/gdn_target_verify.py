"""Atlas A2/A3 & A5 Triton-Ascend GDN fixed-width speculative target verify kernel.

Supports both ungated verification (arbitrary K <= 256, V) and single-launch 2-pass
fused gated RMSNorm verification (``silu`` or ``sigmoid``), keeping peak UB <= 105 KiB
on 192 KiB Atlas A2/A3 AIV cores with strided QKV/Z/state views, int64 outer pool
addressing, and O(1) read-only initial state + per-step snapshot buffers.
"""

from contextlib import nullcontext
from typing import Optional

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from ....torch_native.attention.gdn.gdn_target_verify import (
    _validate_gdn_target_verify_inputs,
)


@triton.jit
def _sigmoid_safe_f32(x):
    xc = tl.minimum(tl.maximum(x, -40.0), 40.0)
    return 1.0 / (1.0 + tl.exp(-xc))


@triton.jit
def _silu_safe_f32(x):
    xc = tl.maximum(x, -40.0)
    return xc / (1.0 + tl.exp(-xc))


@triton.jit(
    do_not_specialize=[
        "total_tiles",
        "scale",
        "l2norm_eps",
        "stride_q_token",
        "stride_q_head",
        "stride_k_token",
        "stride_k_head",
        "stride_v_token",
        "stride_v_head",
        "stride_a_token",
        "stride_a_head",
        "stride_b_token",
        "stride_b_head",
        "initial_stride_0",
        "initial_stride_1",
        "snapshot_stride_0",
        "snapshot_stride_1",
        "snapshot_stride_2",
    ]
)
def _gdn_target_verify_kernel(
    A_log_ptr,
    dt_bias_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    a_ptr,
    b_ptr,
    initial_state_ptr,
    initial_indices_ptr,
    snapshot_ptr,
    snapshot_indices_ptr,
    out_ptr,
    total_tiles,
    scale,
    l2norm_eps,
    stride_q_token,
    stride_q_head,
    stride_q_dim,
    stride_k_token,
    stride_k_head,
    stride_k_dim,
    stride_v_token,
    stride_v_head,
    stride_v_dim,
    stride_a_token,
    stride_a_head,
    stride_b_token,
    stride_b_head,
    initial_stride_0,
    initial_stride_1,
    initial_stride_2,
    initial_stride_3,
    snapshot_stride_0,
    snapshot_stride_1,
    snapshot_stride_2,
    snapshot_stride_3,
    snapshot_stride_4,
    H_Q: tl.constexpr,
    H_K: tl.constexpr,
    H_V: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    STEPS: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    NV_TILES: tl.constexpr,
    USE_QK_L2NORM: tl.constexpr,
    GATES_ARE_PREACTIVATED: tl.constexpr,
):
    """Persistent 1D-grid GDN speculative verify (BV * BK * 4B <= 32 KiB UB)."""
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)

    offset_k = tl.arange(0, BK)
    mask_k = offset_k < K
    q_ratio: tl.constexpr = H_V // H_Q
    k_ratio: tl.constexpr = H_V // H_K
    out_dt = out_ptr.dtype.element_ty
    snap_dt = snapshot_ptr.dtype.element_ty

    for tile_idx in tl.range(pid, total_tiles, num_programs):
        pid_v = tile_idx % NV_TILES
        rem = tile_idx // NV_TILES
        pid_hv = rem % H_V
        pid_batch = rem // H_V

        batch_i64 = pid_batch.to(tl.int64)
        hv_i64 = pid_hv.to(tl.int64)
        q_head_i64 = (pid_hv // q_ratio).to(tl.int64)
        k_head_i64 = (pid_hv // k_ratio).to(tl.int64)

        offset_v = pid_v * BV + tl.arange(0, BV)
        mask_v = offset_v < V
        mask_state = mask_v[:, None] & mask_k[None, :]

        initial_idx = tl.load(initial_indices_ptr + batch_i64).to(tl.int64)
        snapshot_idx = tl.load(snapshot_indices_ptr + batch_i64).to(tl.int64)

        if initial_idx >= 0:
            init_base = initial_idx * initial_stride_0 + hv_i64 * initial_stride_1
            init_offs = (
                offset_v[:, None] * initial_stride_2
                + offset_k[None, :] * initial_stride_3
            )
            state = tl.load(
                (initial_state_ptr + init_base) + init_offs,
                mask=mask_state,
                other=0.0,
            ).to(tl.float32)
        else:
            state = tl.zeros((BV, BK), dtype=tl.float32)

        neg_exp_a = tl.zeros((), dtype=tl.float32)
        dt_bias_val = tl.zeros((), dtype=tl.float32)
        if not GATES_ARE_PREACTIVATED:
            neg_exp_a = -tl.exp(tl.load(A_log_ptr + hv_i64).to(tl.float32))
            dt_bias_val = tl.load(dt_bias_ptr + hv_i64).to(tl.float32)

        snap_inner = (
            offset_v[:, None] * snapshot_stride_3
            + offset_k[None, :] * snapshot_stride_4
        )

        for step in range(0, STEPS):
            step_i64 = step.to(tl.int64)
            token_i64 = batch_i64 * STEPS + step_i64

            q_vec = tl.load(
                (q_ptr + token_i64 * stride_q_token + q_head_i64 * stride_q_head)
                + offset_k * stride_q_dim,
                mask=mask_k,
                other=0.0,
            ).to(tl.float32)
            k_vec = tl.load(
                (k_ptr + token_i64 * stride_k_token + k_head_i64 * stride_k_head)
                + offset_k * stride_k_dim,
                mask=mask_k,
                other=0.0,
            ).to(tl.float32)
            v_vec = tl.load(
                (v_ptr + token_i64 * stride_v_token + hv_i64 * stride_v_head)
                + offset_v * stride_v_dim,
                mask=mask_v,
                other=0.0,
            ).to(tl.float32)

            if USE_QK_L2NORM:
                q_vec = q_vec * tl.rsqrt(tl.sum(q_vec * q_vec, axis=0) + l2norm_eps)
                k_vec = k_vec * tl.rsqrt(tl.sum(k_vec * k_vec, axis=0) + l2norm_eps)
            q_vec = q_vec * scale

            a_val = tl.load(
                a_ptr + token_i64 * stride_a_token + hv_i64 * stride_a_head
            ).to(tl.float32)
            b_val = tl.load(
                b_ptr + token_i64 * stride_b_token + hv_i64 * stride_b_head
            ).to(tl.float32)

            if GATES_ARE_PREACTIVATED:
                decay = tl.exp(a_val)
                beta = b_val
            else:
                x_gate = a_val + dt_bias_val
                sp_gate = tl.where(
                    x_gate <= 20.0,
                    tl.log(1.0 + tl.exp(tl.minimum(x_gate, 20.0))),
                    x_gate,
                )
                decay = tl.exp(neg_exp_a * sp_gate)
                beta = _sigmoid_safe_f32(b_val)

            state = state * decay
            v_pred = tl.sum(state * k_vec[None, :], axis=1)
            delta = (v_vec - v_pred) * beta
            state = state + delta[:, None] * k_vec[None, :]
            output = tl.sum(state * q_vec[None, :], axis=1)

            tl.store(
                (out_ptr + (token_i64 * H_V + hv_i64) * V) + offset_v,
                output.to(out_dt),
                mask=mask_v,
            )
            if snapshot_idx >= 0:
                snap_base = (
                    snapshot_idx * snapshot_stride_0
                    + step_i64 * snapshot_stride_1
                    + hv_i64 * snapshot_stride_2
                )
                tl.store(
                    (snapshot_ptr + snap_base) + snap_inner,
                    state.to(snap_dt),
                    mask=mask_state,
                )


@triton.jit(
    do_not_specialize=[
        "total_heads",
        "scale",
        "l2norm_eps",
        "norm_eps",
        "stride_q_token",
        "stride_q_head",
        "stride_k_token",
        "stride_k_head",
        "stride_v_token",
        "stride_v_head",
        "stride_z_token",
        "stride_z_head",
        "stride_a_token",
        "stride_a_head",
        "stride_b_token",
        "stride_b_head",
        "initial_stride_0",
        "initial_stride_1",
        "snapshot_stride_0",
        "snapshot_stride_1",
        "snapshot_stride_2",
    ]
)
def _gdn_target_verify_gated_rmsnorm_2pass_kernel(
    A_log_ptr,
    dt_bias_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    z_ptr,
    norm_w_ptr,
    a_ptr,
    b_ptr,
    initial_state_ptr,
    initial_indices_ptr,
    snapshot_ptr,
    snapshot_indices_ptr,
    o0_scratch_ptr,
    out_ptr,
    total_heads,
    scale,
    l2norm_eps,
    norm_eps,
    stride_q_token,
    stride_q_head,
    stride_q_dim,
    stride_k_token,
    stride_k_head,
    stride_k_dim,
    stride_v_token,
    stride_v_head,
    stride_v_dim,
    stride_z_token,
    stride_z_head,
    stride_z_dim,
    stride_a_token,
    stride_a_head,
    stride_b_token,
    stride_b_head,
    initial_stride_0,
    initial_stride_1,
    initial_stride_2,
    initial_stride_3,
    snapshot_stride_0,
    snapshot_stride_1,
    snapshot_stride_2,
    snapshot_stride_3,
    snapshot_stride_4,
    H_Q: tl.constexpr,
    H_K: tl.constexpr,
    H_V: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    HALF_V: tl.constexpr,
    STEPS: tl.constexpr,
    BK: tl.constexpr,
    BHV: tl.constexpr,
    USE_QK_L2NORM: tl.constexpr,
    GATES_ARE_PREACTIVATED: tl.constexpr,
    USE_SILU: tl.constexpr,
):
    """Single-launch 2-pass V/2 GDN verify + fused gated RMSNorm (silu/sigmoid).

    Pass 1 holds only the top [HALF_V, K] state tile (<= 32 KiB) in UB, writes
    top-half snapshots and stores o0 to L2-resident o0_scratch. Pass 2 loads the
    bottom [HALF_V, K] state tile (st0 is dead), writes bottom-half snapshots,
    reloads o0, and applies exact full-V RMSNormGated before storing out.
    """
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)

    offset_k = tl.arange(0, BK)
    mask_k = offset_k < K
    offset_v0 = tl.arange(0, BHV)
    offset_v1 = HALF_V + offset_v0
    mask_v0 = offset_v0 < HALF_V
    mask_v1 = offset_v1 < V
    mask_st0 = mask_v0[:, None] & mask_k[None, :]
    mask_st1 = mask_v1[:, None] & mask_k[None, :]

    nw0 = tl.load(norm_w_ptr + offset_v0, mask=mask_v0, other=0.0).to(tl.float32)
    nw1 = tl.load(norm_w_ptr + offset_v1, mask=mask_v1, other=0.0).to(tl.float32)

    q_ratio: tl.constexpr = H_V // H_Q
    k_ratio: tl.constexpr = H_V // H_K
    inv_v: tl.constexpr = 1.0 / V
    out_dt = out_ptr.dtype.element_ty
    snap_dt = snapshot_ptr.dtype.element_ty

    init_inner0 = (
        offset_v0[:, None] * initial_stride_2 + offset_k[None, :] * initial_stride_3
    )
    init_inner1 = (
        offset_v1[:, None] * initial_stride_2 + offset_k[None, :] * initial_stride_3
    )
    snap_inner0 = (
        offset_v0[:, None] * snapshot_stride_3 + offset_k[None, :] * snapshot_stride_4
    )
    snap_inner1 = (
        offset_v1[:, None] * snapshot_stride_3 + offset_k[None, :] * snapshot_stride_4
    )

    for head_idx in tl.range(pid, total_heads, num_programs):
        pid_hv = head_idx % H_V
        pid_batch = head_idx // H_V
        batch_i64 = pid_batch.to(tl.int64)
        hv_i64 = pid_hv.to(tl.int64)
        q_head_i64 = (pid_hv // q_ratio).to(tl.int64)
        k_head_i64 = (pid_hv // k_ratio).to(tl.int64)

        initial_idx = tl.load(initial_indices_ptr + batch_i64).to(tl.int64)
        snapshot_idx = tl.load(snapshot_indices_ptr + batch_i64).to(tl.int64)

        neg_exp_a = tl.zeros((), dtype=tl.float32)
        dt_bias_val = tl.zeros((), dtype=tl.float32)
        if not GATES_ARE_PREACTIVATED:
            neg_exp_a = -tl.exp(tl.load(A_log_ptr + hv_i64).to(tl.float32))
            dt_bias_val = tl.load(dt_bias_ptr + hv_i64).to(tl.float32)

        # -------- Pass 1: top half v in [0, HALF_V) --------
        if initial_idx >= 0:
            init_base = initial_idx * initial_stride_0 + hv_i64 * initial_stride_1
            st0 = tl.load(
                (initial_state_ptr + init_base) + init_inner0,
                mask=mask_st0,
                other=0.0,
            ).to(tl.float32)
        else:
            st0 = tl.zeros((BHV, BK), dtype=tl.float32)

        for step in range(0, STEPS):
            step_i64 = step.to(tl.int64)
            token_i64 = batch_i64 * STEPS + step_i64

            q_vec = tl.load(
                (q_ptr + token_i64 * stride_q_token + q_head_i64 * stride_q_head)
                + offset_k * stride_q_dim,
                mask=mask_k,
                other=0.0,
            ).to(tl.float32)
            k_vec = tl.load(
                (k_ptr + token_i64 * stride_k_token + k_head_i64 * stride_k_head)
                + offset_k * stride_k_dim,
                mask=mask_k,
                other=0.0,
            ).to(tl.float32)
            v0 = tl.load(
                (v_ptr + token_i64 * stride_v_token + hv_i64 * stride_v_head)
                + offset_v0 * stride_v_dim,
                mask=mask_v0,
                other=0.0,
            ).to(tl.float32)

            if USE_QK_L2NORM:
                q_vec = q_vec * tl.rsqrt(tl.sum(q_vec * q_vec, axis=0) + l2norm_eps)
                k_vec = k_vec * tl.rsqrt(tl.sum(k_vec * k_vec, axis=0) + l2norm_eps)
            q_vec = q_vec * scale

            a_val = tl.load(
                a_ptr + token_i64 * stride_a_token + hv_i64 * stride_a_head
            ).to(tl.float32)
            b_val = tl.load(
                b_ptr + token_i64 * stride_b_token + hv_i64 * stride_b_head
            ).to(tl.float32)

            if GATES_ARE_PREACTIVATED:
                decay = tl.exp(a_val)
                beta = b_val
            else:
                x_gate = a_val + dt_bias_val
                sp_gate = tl.where(
                    x_gate <= 20.0,
                    tl.log(1.0 + tl.exp(tl.minimum(x_gate, 20.0))),
                    x_gate,
                )
                decay = tl.exp(neg_exp_a * sp_gate)
                beta = _sigmoid_safe_f32(b_val)

            st0 = st0 * decay
            d0 = (v0 - tl.sum(st0 * k_vec[None, :], axis=1)) * beta
            st0 = st0 + d0[:, None] * k_vec[None, :]

            if snapshot_idx >= 0:
                snap_base = (
                    snapshot_idx * snapshot_stride_0
                    + step_i64 * snapshot_stride_1
                    + hv_i64 * snapshot_stride_2
                )
                tl.store(
                    (snapshot_ptr + snap_base) + snap_inner0,
                    st0.to(snap_dt),
                    mask=mask_st0,
                )

            o0 = tl.where(mask_v0, tl.sum(st0 * q_vec[None, :], axis=1), 0.0)
            tl.store(
                (o0_scratch_ptr + (token_i64 * H_V + hv_i64) * BHV) + offset_v0,
                o0,
            )

        # -------- Pass 2: bottom half v in [HALF_V, V) + Fused RMSNormGated --------
        if initial_idx >= 0:
            init_base = initial_idx * initial_stride_0 + hv_i64 * initial_stride_1
            st1 = tl.load(
                (initial_state_ptr + init_base) + init_inner1,
                mask=mask_st1,
                other=0.0,
            ).to(tl.float32)
        else:
            st1 = tl.zeros((BHV, BK), dtype=tl.float32)

        for step in range(0, STEPS):
            step_i64 = step.to(tl.int64)
            token_i64 = batch_i64 * STEPS + step_i64

            q_vec = tl.load(
                (q_ptr + token_i64 * stride_q_token + q_head_i64 * stride_q_head)
                + offset_k * stride_q_dim,
                mask=mask_k,
                other=0.0,
            ).to(tl.float32)
            k_vec = tl.load(
                (k_ptr + token_i64 * stride_k_token + k_head_i64 * stride_k_head)
                + offset_k * stride_k_dim,
                mask=mask_k,
                other=0.0,
            ).to(tl.float32)
            v1 = tl.load(
                (v_ptr + token_i64 * stride_v_token + hv_i64 * stride_v_head)
                + offset_v1 * stride_v_dim,
                mask=mask_v1,
                other=0.0,
            ).to(tl.float32)

            if USE_QK_L2NORM:
                q_vec = q_vec * tl.rsqrt(tl.sum(q_vec * q_vec, axis=0) + l2norm_eps)
                k_vec = k_vec * tl.rsqrt(tl.sum(k_vec * k_vec, axis=0) + l2norm_eps)
            q_vec = q_vec * scale

            a_val = tl.load(
                a_ptr + token_i64 * stride_a_token + hv_i64 * stride_a_head
            ).to(tl.float32)
            b_val = tl.load(
                b_ptr + token_i64 * stride_b_token + hv_i64 * stride_b_head
            ).to(tl.float32)

            if GATES_ARE_PREACTIVATED:
                decay = tl.exp(a_val)
                beta = b_val
            else:
                x_gate = a_val + dt_bias_val
                sp_gate = tl.where(
                    x_gate <= 20.0,
                    tl.log(1.0 + tl.exp(tl.minimum(x_gate, 20.0))),
                    x_gate,
                )
                decay = tl.exp(neg_exp_a * sp_gate)
                beta = _sigmoid_safe_f32(b_val)

            st1 = st1 * decay
            d1 = (v1 - tl.sum(st1 * k_vec[None, :], axis=1)) * beta
            st1 = st1 + d1[:, None] * k_vec[None, :]

            if snapshot_idx >= 0:
                snap_base = (
                    snapshot_idx * snapshot_stride_0
                    + step_i64 * snapshot_stride_1
                    + hv_i64 * snapshot_stride_2
                )
                tl.store(
                    (snapshot_ptr + snap_base) + snap_inner1,
                    st1.to(snap_dt),
                    mask=mask_st1,
                )

            o1 = tl.where(mask_v1, tl.sum(st1 * q_vec[None, :], axis=1), 0.0)
            o0 = tl.load(
                (o0_scratch_ptr + (token_i64 * H_V + hv_i64) * BHV) + offset_v0,
            )

            sq = tl.sum(o0 * o0, axis=0) + tl.sum(o1 * o1, axis=0)
            rstd = tl.rsqrt(sq * inv_v + norm_eps)

            z_base = token_i64 * stride_z_token + hv_i64 * stride_z_head
            zv0 = tl.load(
                (z_ptr + z_base) + offset_v0 * stride_z_dim, mask=mask_v0, other=0.0
            ).to(tl.float32)
            zv1 = tl.load(
                (z_ptr + z_base) + offset_v1 * stride_z_dim, mask=mask_v1, other=0.0
            ).to(tl.float32)

            if USE_SILU:
                g0 = _silu_safe_f32(zv0)
                g1 = _silu_safe_f32(zv1)
            else:
                g0 = _sigmoid_safe_f32(zv0)
                g1 = _sigmoid_safe_f32(zv1)

            out_base = (token_i64 * H_V + hv_i64) * V
            tl.store(
                (out_ptr + out_base) + offset_v0,
                ((o0 * rstd) * nw0 * g0).to(out_dt),
                mask=mask_v0,
            )
            tl.store(
                (out_ptr + out_base) + offset_v1,
                ((o1 * rstd) * nw1 * g1).to(out_dt),
                mask=mask_v1,
            )


def gdn_target_verify(
    *,
    A_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    initial_state_source: torch.Tensor,
    initial_state_indices: torch.Tensor,
    intermediate_states_buffer: torch.Tensor,
    intermediate_state_indices: torch.Tensor,
    cache_steps: int,
    scale: Optional[float] = None,
    use_qk_l2norm: bool = True,
    l2norm_eps: float = 1e-6,
    gates_are_preactivated: Optional[bool] = None,
    z: Optional[torch.Tensor] = None,
    norm_weight: Optional[torch.Tensor] = None,
    norm_eps: float = 1e-6,
    gate_act: str = "silu",
) -> torch.Tensor:
    """GDN fixed-width speculative verification with per-step snapshots and optional gated RMSNorm."""
    (
        a,
        b,
        batch,
        tokens,
        h_q,
        h_k,
        h_v,
        key_dim,
        value_dim,
        scale_f,
        preactivated,
    ) = _validate_gdn_target_verify_inputs(
        A_log=A_log,
        dt_bias=dt_bias,
        q=q,
        k=k,
        v=v,
        a=a,
        b=b,
        initial_state_source=initial_state_source,
        initial_state_indices=initial_state_indices,
        intermediate_states_buffer=intermediate_states_buffer,
        intermediate_state_indices=intermediate_state_indices,
        cache_steps=cache_steps,
        scale=scale,
        use_qk_l2norm=use_qk_l2norm,
        l2norm_eps=l2norm_eps,
        gates_are_preactivated=gates_are_preactivated,
        z=z,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        gate_act=gate_act,
    )

    out = torch.empty((1, tokens, h_v, value_dim), dtype=v.dtype, device=v.device)
    if tokens == 0:
        return out

    a_log_arg = A_log.reshape(-1).contiguous() if A_log is not None else q
    dt_bias_arg = dt_bias.reshape(-1).contiguous() if dt_bias is not None else q
    init_idx_arg = initial_state_indices.contiguous()
    snap_idx_arg = intermediate_state_indices.contiguous()

    bk = triton.next_power_of_2(key_dim)
    dev_ctx = (
        torch.npu.device(q.device)
        if q.device.type == "npu" and hasattr(torch, "npu")
        else nullcontext()
    )

    with dev_ctx:
        # Single-launch fused gated RMSNorm fast path (covers K,V <= 128)
        if (
            z is not None
            and norm_weight is not None
            and key_dim <= 128
            and value_dim <= 128
            and value_dim >= 2
            and value_dim % 2 == 0
        ):
            half_v = value_dim // 2
            # Guarantee >= 32-byte (8 FP32) row alignment on o0_scratch across AIV cores.
            bhv = max(8, triton.next_power_of_2(half_v))
            nw_arg = norm_weight.contiguous()
            o0_scratch = torch.empty(
                (tokens, h_v, bhv), dtype=torch.float32, device=v.device
            )
            total_heads = batch * h_v
            grid = (min(total_heads, 65535),)
            _gdn_target_verify_gated_rmsnorm_2pass_kernel[grid](
                a_log_arg,
                dt_bias_arg,
                q,
                k,
                v,
                z,
                nw_arg,
                a,
                b,
                initial_state_source,
                init_idx_arg,
                intermediate_states_buffer,
                snap_idx_arg,
                o0_scratch,
                out,
                total_heads,
                scale_f,
                float(l2norm_eps),
                float(norm_eps),
                q.stride(1),
                q.stride(2),
                q.stride(3),
                k.stride(1),
                k.stride(2),
                k.stride(3),
                v.stride(1),
                v.stride(2),
                v.stride(3),
                z.stride(1),
                z.stride(2),
                z.stride(3),
                a.stride(0),
                a.stride(1),
                b.stride(0),
                b.stride(1),
                initial_state_source.stride(0),
                initial_state_source.stride(1),
                initial_state_source.stride(2),
                initial_state_source.stride(3),
                intermediate_states_buffer.stride(0),
                intermediate_states_buffer.stride(1),
                intermediate_states_buffer.stride(2),
                intermediate_states_buffer.stride(3),
                intermediate_states_buffer.stride(4),
                H_Q=h_q,
                H_K=h_k,
                H_V=h_v,
                K=key_dim,
                V=value_dim,
                HALF_V=half_v,
                STEPS=cache_steps,
                BK=bk,
                BHV=bhv,
                USE_QK_L2NORM=bool(use_qk_l2norm),
                GATES_ARE_PREACTIVATED=preactivated,
                USE_SILU=(gate_act == "silu"),
                multibuffer=False,
            )
            return out

        # General ungated kernel (also handles V > 128 or odd V with post-norm)
        max_bv = 64 if bk <= 128 else 32
        bv = min(max_bv, triton.next_power_of_2(value_dim))
        nv_tiles = triton.cdiv(value_dim, bv)
        total_tiles = batch * h_v * nv_tiles
        grid = (min(total_tiles, 65535),)
        _gdn_target_verify_kernel[grid](
            a_log_arg,
            dt_bias_arg,
            q,
            k,
            v,
            a,
            b,
            initial_state_source,
            init_idx_arg,
            intermediate_states_buffer,
            snap_idx_arg,
            out,
            total_tiles,
            scale_f,
            float(l2norm_eps),
            q.stride(1),
            q.stride(2),
            q.stride(3),
            k.stride(1),
            k.stride(2),
            k.stride(3),
            v.stride(1),
            v.stride(2),
            v.stride(3),
            a.stride(0),
            a.stride(1),
            b.stride(0),
            b.stride(1),
            initial_state_source.stride(0),
            initial_state_source.stride(1),
            initial_state_source.stride(2),
            initial_state_source.stride(3),
            intermediate_states_buffer.stride(0),
            intermediate_states_buffer.stride(1),
            intermediate_states_buffer.stride(2),
            intermediate_states_buffer.stride(3),
            intermediate_states_buffer.stride(4),
            H_Q=h_q,
            H_K=h_k,
            H_V=h_v,
            K=key_dim,
            V=value_dim,
            STEPS=cache_steps,
            BK=bk,
            BV=bv,
            NV_TILES=nv_tiles,
            USE_QK_L2NORM=bool(use_qk_l2norm),
            GATES_ARE_PREACTIVATED=preactivated,
            multibuffer=False,
        )

        if z is not None and norm_weight is not None:
            o_f = out.float()
            rstd = torch.rsqrt(o_f.square().mean(dim=-1, keepdim=True) + norm_eps)
            zf = z.float()
            act = F.silu(zf) if gate_act == "silu" else torch.sigmoid(zf)
            out = (
                (o_f * rstd) * norm_weight.float().view(1, 1, 1, value_dim) * act
            ).to(v.dtype)
    return out
