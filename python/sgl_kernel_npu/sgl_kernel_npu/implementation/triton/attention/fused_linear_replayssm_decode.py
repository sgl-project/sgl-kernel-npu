"""Pure-Vector Ascend NPU Triton kernel for ReplaySSM buffered linear-attn decode."""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl
from sgl_kernel_npu.utils.triton_utils import get_device_properties

# Match PyTorch F.softplus default threshold=20.0 so exp(x) never overflows in fp32.
_SOFTPLUS_THRESHOLD = 20.0
# Epsilon inside sqrt(||x||^2 + eps) matching GDN/KDA fused L2 normalization.
_L2_NORM_EPS = 1e-6
# On Ascend A2/A3 (192 KB Unified Buffer), BV=64 keeps a [64, 128] fp32 tile at 32 KB
# and prevents UB overflow on bulk ring loads and flush paths.
_MAX_BLOCK_V = 64
# Bulk-load ring history in one 2D tile when 1 < L <= 32; larger rings stream per step.
_MAX_BULK_CACHE_LEN = 32


def _maybe_contiguous(x: torch.Tensor) -> torch.Tensor:
    return x if x.is_contiguous() else x.contiguous()


@triton.jit(do_not_specialize=["B"])
def _fused_linear_replayssm_decode_kernel(
    mixed_qkv,  # [B, 2*H*K + HV*V] packed (q | k | v) after conv1d
    a,  # GDN: [B, HV] ; KDA: [B, HV, K]
    b,  # [B, HV]
    A_log,  # [HV]
    dt_bias,  # GDN: [HV] ; KDA: [HV, K]
    o,  # [B, 1, HV, V]
    h0,  # [num_slots, HV, V, K]
    ht,  # [num_slots, HV, V, K] (== h0)
    d_cache,  # [num_slots, HV, L, V]
    k_cache,  # [num_slots, H,  L, K]
    g_cache,  # GDN: [num_slots, HV, L] ; KDA: [num_slots, HV, L, K] (fp32)
    ssm_state_indices,  # [B]
    write_pos,  # [B] int32
    force_flush,  # [B] int32
    scale,
    lower_bound,
    B,
    stride_mixed_qkv_tok: tl.constexpr,
    stride_a_tok: tl.constexpr,
    stride_b_tok: tl.constexpr,
    stride_init_state_token: tl.constexpr,
    stride_final_state_token: tl.constexpr,
    stride_indices_seq: tl.constexpr,
    stride_d_slot: tl.constexpr,
    stride_k_slot: tl.constexpr,
    stride_g_slot: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    MAX_CACHE_LEN: tl.constexpr,
    BC: tl.constexpr,
    SOFTPLUS_THRESHOLD: tl.constexpr,
    L2_NORM_EPS: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    HAS_FORCE_FLUSH: tl.constexpr,
    IS_KDA: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    HAS_RING: tl.constexpr,
    USE_BULK_RING: tl.constexpr,
):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    total_tiles = B * HV

    o_k = tl.arange(0, BK)
    mask_k = o_k < K
    o_base_v = tl.arange(0, BV)
    NV: tl.constexpr = (V + BV - 1) // BV

    if USE_BULK_RING:
        o_c = tl.arange(0, BC)
        if not IS_KDA:
            upper_tri = o_c[:, None] < o_c[None, :]

    for g_idx in tl.range(pid, total_tiles, num_programs):
        i_n = g_idx // HV
        i_hv = g_idx % HV
        i_h = i_hv // (HV // H)

        state_idx = tl.load(ssm_state_indices + i_n * stride_indices_seq).to(tl.int64)
        if state_idx < 0:
            for i_v in tl.static_range(0, NV):
                o_v = i_v * BV + o_base_v
                p_o = o + (i_n * HV + i_hv) * V + o_v
                tl.store(p_o, tl.zeros([BV], dtype=o.dtype.element_ty), mask=o_v < V)
        else:
            b_write_pos = tl.load(write_pos + i_n).to(tl.int32)
            b_is_flush = b_write_pos >= MAX_CACHE_LEN - 1
            if HAS_FORCE_FLUSH:
                b_is_flush = b_is_flush | (tl.load(force_flush + i_n) != 0)
            b_wp_clamped = tl.maximum(0, tl.minimum(b_write_pos, MAX_CACHE_LEN))

            # Load q and k once per (sequence, value-head); both are contiguous along K.
            p_mix = mixed_qkv + i_n * stride_mixed_qkv_tok
            b_q = tl.load(p_mix + i_h * K + o_k, mask=mask_k, other=0.0).to(tl.float32)
            b_k = tl.load(p_mix + H * K + i_h * K + o_k, mask=mask_k, other=0.0).to(
                tl.float32
            )
            if USE_QK_L2NORM_IN_KERNEL:
                b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + L2_NORM_EPS)
                b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + L2_NORM_EPS)
            b_q_s = b_q * scale
            cur_kq = tl.sum(b_k * b_q_s)

            A_log_val = tl.load(A_log + i_hv).to(tl.float32)
            b_val = tl.load(b + i_n * stride_b_tok + i_hv).to(tl.float32)
            beta_val = tl.sigmoid(b_val).to(b.dtype.element_ty).to(tl.float32)

            if not IS_KDA:
                a_val = tl.load(a + i_n * stride_a_tok + i_hv).to(tl.float32)
                dt_bias_val = tl.load(dt_bias + i_hv).to(tl.float32)
                x = a_val + dt_bias_val
                softplus_x = tl.where(
                    x <= SOFTPLUS_THRESHOLD, tl.log(1.0 + tl.exp(x)), x
                )
                g_cur = -tl.exp(A_log_val) * softplus_x
            else:
                p_a = a + i_n * stride_a_tok + i_hv * K + o_k
                p_dt = dt_bias + i_hv * K + o_k
                b_a = tl.load(p_a, mask=mask_k, other=0.0).to(tl.float32)
                b_dt = tl.load(p_dt, mask=mask_k, other=0.0).to(tl.float32)
                x = b_a + b_dt
                if USE_LOWER_BOUND:
                    g_cur = lower_bound * tl.sigmoid(tl.exp(A_log_val) * x)
                else:
                    softplus_x = tl.where(
                        x <= SOFTPLUS_THRESHOLD, tl.log(1.0 + tl.exp(x)), x
                    )
                    g_cur = -tl.exp(A_log_val) * softplus_x
            alpha_cur = tl.exp(g_cur)
            q_eff = b_q_s * alpha_cur
            k_eff = b_k * alpha_cur

            # Compute ring prefix stats before loading the 2D h0 tile so ring
            # intermediates do not overlap with h0 in Unified Buffer.
            if USE_BULK_RING:
                mask_c = o_c < b_wp_clamped
                if not IS_KDA:
                    total_decay = tl.full((), 1.0, tl.float32)
                    W_all = tl.zeros([BC], dtype=tl.float32)
                    if b_wp_clamped > 0:
                        p_g_all = (
                            g_cache
                            + state_idx * stride_g_slot
                            + i_hv * MAX_CACHE_LEN
                            + o_c
                        )
                        g_hist = tl.load(p_g_all, mask=mask_c, other=0.0).to(tl.float32)
                        total_decay = tl.exp(tl.sum(g_hist, axis=0))
                        g_suffix = tl.sum(
                            tl.where(upper_tri, g_hist[None, :], 0.0), axis=1
                        )
                        W_all = tl.where(mask_c, tl.exp(g_suffix), 0.0)
                else:
                    total_decay = tl.full([BK], 1.0, tl.float32)
                    W_all = tl.zeros([BC, BK], dtype=tl.float32)
                    if b_wp_clamped > 0:
                        p_g_all = (
                            g_cache
                            + state_idx * stride_g_slot
                            + (i_hv * MAX_CACHE_LEN + o_c[:, None]) * K
                            + o_k[None, :]
                        )
                        g_hist = tl.load(
                            p_g_all,
                            mask=mask_c[:, None] & mask_k[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        g_sum = tl.sum(g_hist, axis=0)
                        total_decay = tl.exp(g_sum)
                        g_suffix = g_sum[None, :] - tl.cumsum(g_hist, axis=0)
                        W_all = tl.where(mask_c[:, None], tl.exp(g_suffix), 0.0)
            elif HAS_RING:
                if not IS_KDA:
                    g_sum = tl.full((), 0.0, tl.float32)
                    for step_idx in tl.range(0, b_wp_clamped):
                        p_g_step = (
                            g_cache
                            + state_idx * stride_g_slot
                            + i_hv * MAX_CACHE_LEN
                            + step_idx
                        )
                        g_sum += tl.load(p_g_step).to(tl.float32)
                    total_decay = tl.exp(g_sum)
                else:
                    g_sum = tl.zeros([BK], dtype=tl.float32)
                    for step_idx in tl.range(0, b_wp_clamped):
                        p_g_step = (
                            g_cache
                            + state_idx * stride_g_slot
                            + (i_hv * MAX_CACHE_LEN + step_idx) * K
                            + o_k
                        )
                        g_sum += tl.load(p_g_step, mask=mask_k, other=0.0).to(
                            tl.float32
                        )
                    total_decay = tl.exp(g_sum)

            if not b_is_flush:
                if HAS_RING:
                    if USE_BULK_RING:
                        coef_q = tl.zeros([BC], dtype=tl.float32)
                        coef_k = tl.zeros([BC], dtype=tl.float32)
                        if b_wp_clamped > 0:
                            p_k_all = (
                                k_cache
                                + state_idx * stride_k_slot
                                + (i_h * MAX_CACHE_LEN + o_c[:, None]) * K
                                + o_k[None, :]
                            )
                            k_hist = tl.load(
                                p_k_all,
                                mask=mask_c[:, None] & mask_k[None, :],
                                other=0.0,
                            ).to(tl.float32)
                            if not IS_KDA:
                                coef_q = W_all * tl.sum(
                                    k_hist * q_eff[None, :], axis=1
                                )
                                coef_k = W_all * tl.sum(
                                    k_hist * k_eff[None, :], axis=1
                                )
                            else:
                                wk_all = W_all * k_hist
                                coef_q = tl.sum(wk_all * q_eff[None, :], axis=1)
                                coef_k = tl.sum(wk_all * k_eff[None, :], axis=1)

                    # Fold total_decay into q_h0/k_h0 to avoid scaling the [BV, BK] state tile.
                    q_h0 = q_eff * total_decay
                    k_h0 = k_eff * total_decay
                    wp64 = b_wp_clamped.to(tl.int64)
                    can_write = (b_write_pos >= 0) & (b_write_pos < MAX_CACHE_LEN)
                else:
                    q_h0 = q_eff
                    k_h0 = k_eff

                for i_v in tl.static_range(0, NV):
                    o_v = i_v * BV + o_base_v
                    mask_v = o_v < V

                    dq = tl.zeros([BV], dtype=tl.float32)
                    dk = tl.zeros([BV], dtype=tl.float32)
                    if HAS_RING:
                        if USE_BULK_RING:
                            if b_wp_clamped > 0:
                                p_d_all = (
                                    d_cache
                                    + state_idx * stride_d_slot
                                    + (i_hv * MAX_CACHE_LEN + o_c[:, None]) * V
                                    + o_v[None, :]
                                )
                                d_hist = tl.load(
                                    p_d_all,
                                    mask=mask_c[:, None] & mask_v[None, :],
                                    other=0.0,
                                ).to(tl.float32)
                                dq = tl.sum(d_hist * coef_q[:, None], axis=0)
                                dk = tl.sum(d_hist * coef_k[:, None], axis=0)
                        else:
                            if not IS_KDA:
                                g_suffix = tl.full((), 0.0, tl.float32)
                            else:
                                g_suffix = tl.zeros([BK], dtype=tl.float32)
                            for step_idx in tl.range(0, b_wp_clamped):
                                j = (b_wp_clamped - 1 - step_idx).to(tl.int64)
                                w_j = tl.exp(g_suffix)
                                p_d_j = (
                                    d_cache
                                    + state_idx * stride_d_slot
                                    + (i_hv * MAX_CACHE_LEN + j) * V
                                    + o_v
                                )
                                p_k_j = (
                                    k_cache
                                    + state_idx * stride_k_slot
                                    + (i_h * MAX_CACHE_LEN + j) * K
                                    + o_k
                                )
                                d_j = tl.load(p_d_j, mask=mask_v, other=0.0).to(
                                    tl.float32
                                )
                                k_j = tl.load(p_k_j, mask=mask_k, other=0.0).to(
                                    tl.float32
                                )
                                wk = w_j * k_j
                                dq += d_j * tl.sum(wk * q_eff)
                                dk += d_j * tl.sum(wk * k_eff)
                                if not IS_KDA:
                                    p_g_j = (
                                        g_cache
                                        + state_idx * stride_g_slot
                                        + i_hv * MAX_CACHE_LEN
                                        + j
                                    )
                                    g_suffix += tl.load(p_g_j).to(tl.float32)
                                else:
                                    p_g_j = (
                                        g_cache
                                        + state_idx * stride_g_slot
                                        + (i_hv * MAX_CACHE_LEN + j) * K
                                        + o_k
                                    )
                                    g_suffix += tl.load(
                                        p_g_j, mask=mask_k, other=0.0
                                    ).to(tl.float32)

                    p_h0 = (
                        h0
                        + state_idx * stride_init_state_token
                        + i_hv * V * K
                        + o_v[:, None] * K
                        + o_k[None, :]
                    )
                    v_off = (2 * H * K) + i_hv * V + o_v
                    b_v = tl.load(p_mix + v_off, mask=mask_v, other=0.0).to(tl.float32)
                    b_h = tl.load(
                        p_h0,
                        mask=mask_v[:, None] & mask_k[None, :],
                        other=0.0,
                    ).to(tl.float32)

                    b_state_q = tl.sum(b_h * q_h0[None, :], axis=1) + dq
                    b_state_k = tl.sum(b_h * k_h0[None, :], axis=1) + dk
                    b_d_cur = beta_val * (b_v - b_state_k)
                    b_o = b_state_q + b_d_cur * cur_kq

                    p_o = o + (i_n * HV + i_hv) * V + o_v
                    tl.store(p_o, b_o.to(o.dtype.element_ty), mask=mask_v)
                    if HAS_RING:
                        if can_write:
                            p_cur_d = (
                                d_cache
                                + state_idx * stride_d_slot
                                + (i_hv * MAX_CACHE_LEN + wp64) * V
                                + o_v
                            )
                            tl.store(
                                p_cur_d,
                                b_d_cur.to(d_cache.dtype.element_ty),
                                mask=mask_v,
                            )

                if HAS_RING:
                    if can_write:
                        if i_hv == i_h * (HV // H):
                            p_cur_k = (
                                k_cache
                                + state_idx * stride_k_slot
                                + (i_h * MAX_CACHE_LEN + wp64) * K
                                + o_k
                            )
                            tl.store(
                                p_cur_k,
                                b_k.to(k_cache.dtype.element_ty),
                                mask=mask_k,
                            )
                        if not IS_KDA:
                            p_cur_g = (
                                g_cache
                                + state_idx * stride_g_slot
                                + i_hv * MAX_CACHE_LEN
                                + wp64
                            )
                            tl.store(p_cur_g, g_cur)
                        else:
                            p_cur_g = (
                                g_cache
                                + state_idx * stride_g_slot
                                + (i_hv * MAX_CACHE_LEN + wp64) * K
                                + o_k
                            )
                            tl.store(p_cur_g, g_cur, mask=mask_k)
            else:
                # Flush (natural wrap / force_flush): pure-Vector fold into ht.
                for i_v in tl.static_range(0, NV):
                    o_v = i_v * BV + o_base_v
                    mask_v = o_v < V

                    v_off = (2 * H * K) + i_hv * V + o_v
                    p_h0 = (
                        h0
                        + state_idx * stride_init_state_token
                        + i_hv * V * K
                        + o_v[:, None] * K
                        + o_k[None, :]
                    )
                    b_v = tl.load(p_mix + v_off, mask=mask_v, other=0.0).to(tl.float32)
                    b_h = tl.load(
                        p_h0,
                        mask=mask_v[:, None] & mask_k[None, :],
                        other=0.0,
                    ).to(tl.float32)

                    if HAS_RING:
                        if not IS_KDA:
                            b_h *= total_decay
                        else:
                            b_h *= total_decay[None, :]

                        if USE_BULK_RING and (not IS_KDA):
                            # Reuse precomputed W_all without reloading g_cache inside the loop.
                            for j in tl.range(0, b_wp_clamped):
                                j64 = j.to(tl.int64)
                                p_d_j = (
                                    d_cache
                                    + state_idx * stride_d_slot
                                    + (i_hv * MAX_CACHE_LEN + j64) * V
                                    + o_v
                                )
                                p_k_j = (
                                    k_cache
                                    + state_idx * stride_k_slot
                                    + (i_h * MAX_CACHE_LEN + j64) * K
                                    + o_k
                                )
                                d_j = tl.load(p_d_j, mask=mask_v, other=0.0).to(
                                    tl.float32
                                )
                                k_j = tl.load(p_k_j, mask=mask_k, other=0.0).to(
                                    tl.float32
                                )
                                w_j = tl.sum(tl.where(o_c == j, W_all, 0.0))
                                b_h += (d_j * w_j)[:, None] * k_j[None, :]
                        else:
                            if not IS_KDA:
                                g_suffix = tl.full((), 0.0, tl.float32)
                            else:
                                g_suffix = tl.zeros([BK], dtype=tl.float32)
                            for step_idx in tl.range(0, b_wp_clamped):
                                j = (b_wp_clamped - 1 - step_idx).to(tl.int64)
                                w_j = tl.exp(g_suffix)
                                p_d_j = (
                                    d_cache
                                    + state_idx * stride_d_slot
                                    + (i_hv * MAX_CACHE_LEN + j) * V
                                    + o_v
                                )
                                p_k_j = (
                                    k_cache
                                    + state_idx * stride_k_slot
                                    + (i_h * MAX_CACHE_LEN + j) * K
                                    + o_k
                                )
                                d_j = tl.load(p_d_j, mask=mask_v, other=0.0).to(
                                    tl.float32
                                )
                                k_j = tl.load(p_k_j, mask=mask_k, other=0.0).to(
                                    tl.float32
                                )
                                b_h += d_j[:, None] * (w_j * k_j)[None, :]
                                if not IS_KDA:
                                    p_g_j = (
                                        g_cache
                                        + state_idx * stride_g_slot
                                        + i_hv * MAX_CACHE_LEN
                                        + j
                                    )
                                    g_suffix += tl.load(p_g_j).to(tl.float32)
                                else:
                                    p_g_j = (
                                        g_cache
                                        + state_idx * stride_g_slot
                                        + (i_hv * MAX_CACHE_LEN + j) * K
                                        + o_k
                                    )
                                    g_suffix += tl.load(
                                        p_g_j, mask=mask_k, other=0.0
                                    ).to(tl.float32)

                    if not IS_KDA:
                        b_h *= alpha_cur
                    else:
                        b_h *= alpha_cur[None, :]
                    b_state_k = tl.sum(b_h * b_k[None, :], axis=1)
                    b_d_cur = beta_val * (b_v - b_state_k)
                    b_h += b_d_cur[:, None] * b_k[None, :]
                    b_o = tl.sum(b_h * b_q_s[None, :], axis=1)

                    p_o = o + (i_n * HV + i_hv) * V + o_v
                    p_ht = (
                        ht
                        + state_idx * stride_final_state_token
                        + i_hv * V * K
                        + o_v[:, None] * K
                        + o_k[None, :]
                    )
                    tl.store(p_o, b_o.to(o.dtype.element_ty), mask=mask_v)
                    tl.store(
                        p_ht,
                        b_h.to(ht.dtype.element_ty),
                        mask=mask_v[:, None] & mask_k[None, :],
                    )


def fused_linear_replayssm_decode_triton(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    d_cache: torch.Tensor,
    k_cache: torch.Tensor,
    g_cache: torch.Tensor,
    out: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    write_pos: torch.Tensor,
    force_flush: Optional[torch.Tensor] = None,
    use_qk_l2norm_in_kernel: bool = False,
    is_kda: bool = False,
    lower_bound: Optional[float] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Ascend NPU pure-Vector 1D persistent Triton ReplaySSM decode."""
    if lower_bound is not None and not is_kda:
        raise ValueError("`lower_bound` is only supported when `is_kda=True`.")

    B = mixed_qkv.shape[0]
    if B == 0:
        return out, initial_state

    if initial_state.ndim != 4:
        raise ValueError("`initial_state` must be 4D [num_slots, HV, V, K].")
    num_slots, HV, V, K = initial_state.shape
    H = k_cache.shape[1]
    max_cache_len = d_cache.shape[2]
    s0, s1, s2, s3 = initial_state.stride()
    if not (s3 == 1 and s2 == K and s1 == V * K and s0 >= HV * V * K):
        raise ValueError(
            "`initial_state` inner 3 dims [HV, V, K] must be contiguous with stride(0) >= HV*V*K."
        )
    if not (
        d_cache.is_contiguous()
        and k_cache.is_contiguous()
        and g_cache.is_contiguous()
        and out.is_contiguous()
    ):
        raise ValueError(
            "In-place buffers `d_cache`, `k_cache`, `g_cache`, and `out` must be contiguous."
        )
    expected_g_shape = (
        (num_slots, HV, max_cache_len, K) if is_kda else (num_slots, HV, max_cache_len)
    )
    if (
        d_cache.shape != (num_slots, HV, max_cache_len, V)
        or k_cache.shape != (num_slots, H, max_cache_len, K)
        or g_cache.shape != expected_g_shape
        or out.shape != (B, 1, HV, V)
    ):
        raise ValueError(
            "Mismatched ring or output shapes for fused_linear_replayssm_decode."
        )
    if is_kda:
        a = a.reshape(B, HV, K)
        dt_bias = dt_bias.reshape(HV, K)

    mixed_qkv = _maybe_contiguous(mixed_qkv)
    a = _maybe_contiguous(a)
    b = _maybe_contiguous(b)
    A_log = _maybe_contiguous(A_log)
    dt_bias = _maybe_contiguous(dt_bias)
    write_pos = _maybe_contiguous(write_pos)
    ssm_state_indices = _maybe_contiguous(ssm_state_indices)
    if force_flush is not None:
        force_flush = _maybe_contiguous(force_flush)

    BK = triton.next_power_of_2(K)
    assert triton.cdiv(K, BK) == 1, f"Only NK=1 is supported (got K={K}, BK={BK})."
    has_ring = max_cache_len > 1
    use_bulk_ring = 1 < max_cache_len <= _MAX_BULK_CACHE_LEN
    bc = triton.next_power_of_2(max_cache_len) if use_bulk_ring else 1
    BV = min(triton.next_power_of_2(V), _MAX_BLOCK_V)

    with torch.npu.device(mixed_qkv.device.index):
        _, num_vectorcore = get_device_properties()
        num_programs = max(1, min(B * HV, num_vectorcore))
        grid = (num_programs,)

        _fused_linear_replayssm_decode_kernel[grid](
            mixed_qkv=mixed_qkv,
            a=a,
            b=b,
            A_log=A_log,
            dt_bias=dt_bias,
            o=out,
            h0=initial_state,
            ht=initial_state,
            d_cache=d_cache,
            k_cache=k_cache,
            g_cache=g_cache,
            ssm_state_indices=ssm_state_indices,
            write_pos=write_pos,
            force_flush=force_flush if force_flush is not None else write_pos,
            scale=scale,
            lower_bound=float(lower_bound) if lower_bound is not None else 0.0,
            B=B,
            stride_mixed_qkv_tok=mixed_qkv.stride(0),
            stride_a_tok=a.stride(0),
            stride_b_tok=b.stride(0),
            stride_init_state_token=initial_state.stride(0),
            stride_final_state_token=initial_state.stride(0),
            stride_indices_seq=ssm_state_indices.stride(0),
            stride_d_slot=d_cache.stride(0),
            stride_k_slot=k_cache.stride(0),
            stride_g_slot=g_cache.stride(0),
            H=H,
            HV=HV,
            K=K,
            V=V,
            BK=BK,
            BV=BV,
            MAX_CACHE_LEN=max_cache_len,
            BC=bc,
            SOFTPLUS_THRESHOLD=_SOFTPLUS_THRESHOLD,
            L2_NORM_EPS=_L2_NORM_EPS,
            USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
            HAS_FORCE_FLUSH=force_flush is not None,
            IS_KDA=is_kda,
            USE_LOWER_BOUND=lower_bound is not None,
            HAS_RING=has_ring,
            USE_BULK_RING=use_bulk_ring,
            num_warps=4,
            num_stages=1,
            multibuffer=False,
        )
    return out, initial_state
