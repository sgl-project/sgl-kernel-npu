"""Independent PyTorch reference for ReplaySSM buffered linear-attention decode."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


def fused_linear_replayssm_decode(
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
    """PyTorch reference matching the ReplaySSM buffered decode contract."""
    if lower_bound is not None and not is_kda:
        raise ValueError("`lower_bound` is only supported when `is_kda=True`.")

    B = mixed_qkv.shape[0]
    if B == 0:
        return out, initial_state

    device = mixed_qkv.device
    _, HV, V, K = initial_state.shape
    H = k_cache.shape[1]
    L = d_cache.shape[2]
    G = HV // H
    q_all = mixed_qkv[:, : H * K].view(B, H, K).float()
    k_all = mixed_qkv[:, H * K : 2 * H * K].view(B, H, K).float()
    v_all = mixed_qkv[:, 2 * H * K :].view(B, HV, V).float()
    a_view = a.reshape(B, HV, K).float() if is_kda else a.reshape(B, HV).float()
    b_view = b.reshape(B, HV)
    A_log_view = A_log.reshape(HV).float()
    dt_bias_view = (
        dt_bias.reshape(HV, K).float() if is_kda else dt_bias.reshape(HV).float()
    )
    h_idx = torch.arange(HV, device=device) // G
    k_write_idx = torch.arange(0, HV, G, device=device)

    for n in range(B):
        slot = int(ssm_state_indices[n].item())
        if slot < 0:
            out[n, 0].zero_()
            continue

        wp = int(write_pos[n].item())
        wp_clamped = max(0, min(wp, L))
        is_flush = (wp >= L - 1) or (
            force_flush is not None and int(force_flush[n].item()) != 0
        )

        q_h = q_all[n]  # [H, K]
        k_h = k_all[n]  # [H, K]
        if use_qk_l2norm_in_kernel:
            q_h = q_h / torch.sqrt((q_h * q_h).sum(dim=-1, keepdim=True) + 1e-6)
            k_h = k_h / torch.sqrt((k_h * k_h).sum(dim=-1, keepdim=True) + 1e-6)
        q_s = (q_h * scale).index_select(0, h_idx)  # [HV, K]
        k = k_h.index_select(0, h_idx)  # [HV, K]
        v = v_all[n]  # [HV, V]

        beta = torch.sigmoid(b_view[n].float()).to(b.dtype).float()  # [HV]
        exp_a = torch.exp(A_log_view)  # [HV]
        state = initial_state[slot].float().clone()  # [HV, V, K]

        if is_kda:
            x = a_view[n] + dt_bias_view  # [HV, K]
            if lower_bound is not None:
                g_cur = lower_bound * torch.sigmoid(exp_a[:, None] * x)
            else:
                g_cur = -exp_a[:, None] * F.softplus(x, beta=1.0, threshold=20.0)
            alpha_cur = torch.exp(g_cur)  # [HV, K]
            if wp_clamped > 0:
                g_hist = g_cache[slot, :, :wp_clamped].float()  # [HV, wp, K]
                total_decay = torch.exp(g_hist.sum(dim=1))  # [HV, K]
                state = state * total_decay[:, None, :]
                g_suffix = torch.zeros(HV, K, dtype=torch.float32, device=device)
                for j in range(wp_clamped - 1, -1, -1):
                    w_j = torch.exp(g_suffix)  # [HV, K]
                    d_j = d_cache[slot, :, j].float()  # [HV, V]
                    k_j = k_cache[slot, :, j].float().index_select(0, h_idx)  # [HV, K]
                    state = state + d_j[:, :, None] * (w_j * k_j)[:, None, :]
                    g_suffix = g_suffix + g_hist[:, j]
            state = state * alpha_cur[:, None, :]
        else:
            x = a_view[n] + dt_bias_view  # [HV]
            g_cur = -exp_a * F.softplus(x, beta=1.0, threshold=20.0)
            alpha_cur = torch.exp(g_cur)  # [HV]
            if wp_clamped > 0:
                g_hist = g_cache[slot, :, :wp_clamped].float()  # [HV, wp]
                total_decay = torch.exp(g_hist.sum(dim=1))  # [HV]
                state = state * total_decay[:, None, None]
                g_suffix = torch.zeros(HV, dtype=torch.float32, device=device)
                for j in range(wp_clamped - 1, -1, -1):
                    w_j = torch.exp(g_suffix)  # [HV]
                    d_j = d_cache[slot, :, j].float()  # [HV, V]
                    k_j = k_cache[slot, :, j].float().index_select(0, h_idx)  # [HV, K]
                    state = state + (d_j * w_j[:, None])[:, :, None] * k_j[:, None, :]
                    g_suffix = g_suffix + g_hist[:, j]
            state = state * alpha_cur[:, None, None]

        d_cur = beta[:, None] * (v - (state * k[:, None, :]).sum(dim=-1))  # [HV, V]
        kq = (k * q_s).sum(dim=-1, keepdim=True)  # [HV, 1]
        y = (state * q_s[:, None, :]).sum(dim=-1) + d_cur * kq  # [HV, V]
        out[n, 0] = y.to(out.dtype)

        if is_flush:
            state_new = state + d_cur[:, :, None] * k[:, None, :]
            initial_state[slot] = state_new.to(initial_state.dtype)
        elif 0 <= wp < L:
            d_cache[slot, :, wp] = d_cur.to(d_cache.dtype)
            k_cache[slot, :, wp] = k.index_select(0, k_write_idx).to(k_cache.dtype)
            g_cache[slot, :, wp] = g_cur

    return out, initial_state
