"""Pure PyTorch FP32 reference for fused 3-in-1 GDN Decode + Gated RMSNorm."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


def fused_gdn_decode_rmsnorm(
    projected_states_qkvz: torch.Tensor,
    projected_states_ba: torch.Tensor,
    conv_weights_t: torch.Tensor,
    conv_state: torch.Tensor,
    ssm_state: torch.Tensor,
    cache_indices: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_weight: Optional[torch.Tensor],
    num_k_heads: int,
    num_v_heads: int,
    scale: Optional[float] = None,
    norm_eps: float = 1e-6,
    activation: str = "silu",
    conv_bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact FP32 reference matching Conv1d(k=4, SiLU) + L2Norm + Gating + GDN + RMSNorm*SiLU(z)."""
    nk = int(num_k_heads)
    nv = int(num_v_heads)
    d = int(ssm_state.shape[2])
    bs = int(projected_states_qkvz.shape[0])
    g_ratio = nv // nk
    q_dim = nk * d
    k_dim = nk * d
    v_dim = nv * d
    qkv_dim = q_dim + k_dim + v_dim
    scale_val = float(d**-0.5) if scale is None else float(scale)

    out = torch.zeros(
        (bs, v_dim),
        dtype=projected_states_qkvz.dtype,
        device=projected_states_qkvz.device,
    )
    if bs == 0:
        return out

    w_conv = conv_weights_t.float()  # [4, qkv_dim]
    b_conv = conv_bias.float() if conv_bias is not None else None
    a_log_f = A_log.float()  # [nv]
    dt_bias_f = dt_bias.float()  # [nv]
    nw_f = norm_weight.float() if norm_weight is not None else None  # [d]
    win_len = int(conv_state.shape[1])

    slots = cache_indices.to(torch.int64).tolist()
    for b_idx, slot in enumerate(slots):
        if slot < 0:
            continue

        x_qkv = projected_states_qkvz[b_idx, :qkv_dim]

        # 1. Conv1d (k=4) + SiLU + in-place ConvState shift on trailing 3 slots
        c0 = win_len - 3
        s0 = conv_state[slot, c0].clone()
        s1 = conv_state[slot, c0 + 1].clone()
        s2 = conv_state[slot, c0 + 2].clone()
        conv_state[slot, c0].copy_(s1)
        conv_state[slot, c0 + 1].copy_(s2)
        conv_state[slot, c0 + 2].copy_(x_qkv)

        acc = (
            s0.float() * w_conv[0]
            + s1.float() * w_conv[1]
            + s2.float() * w_conv[2]
            + x_qkv.float() * w_conv[3]
        )
        if b_conv is not None:
            acc = acc + b_conv
        mixed = F.silu(acc)

        q = mixed[:q_dim].view(nk, d)
        k = mixed[q_dim : q_dim + k_dim].view(nk, d)
        v = mixed[q_dim + k_dim : qkv_dim].view(nv, d)

        # 2. Q/K L2Norm + Gating
        q = q / torch.sqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6) * scale_val
        k = k / torch.sqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)

        b_logit = projected_states_ba[b_idx, :nv].float()
        a_val = projected_states_ba[b_idx, nv : 2 * nv].float()
        sp_in = a_val + dt_bias_f
        sp = torch.where(sp_in > 20.0, sp_in, torch.log1p(torch.exp(sp_in)))
        g_val = -torch.exp(a_log_f) * sp
        decay = torch.exp(g_val)  # [nv]
        beta = torch.sigmoid(b_logit)  # [nv]

        # 3. Recurrent Gated Delta Rule state update
        q_exp = q.repeat_interleave(g_ratio, dim=0)  # [nv, d]
        k_exp = k.repeat_interleave(g_ratio, dim=0)  # [nv, d]
        s = ssm_state[slot].float()  # [nv, d, d]
        s = s * decay[:, None, None]
        vhat = (s * k_exp[:, None, :]).sum(dim=-1)  # [nv, d]
        delta = (v - vhat) * beta[:, None]  # [nv, d]
        s = s + delta[:, :, None] * k_exp[:, None, :]
        o = (s * q_exp[:, None, :]).sum(dim=-1)  # [nv, d]
        ssm_state[slot].copy_(s.to(ssm_state.dtype))

        # 4. Optional RMSNorm(o) * gate(z)
        if nw_f is not None:
            z_vec = (
                projected_states_qkvz[b_idx, qkv_dim : qkv_dim + v_dim]
                .float()
                .view(nv, d)
            )
            rstd = torch.rsqrt((o * o).mean(dim=-1, keepdim=True) + float(norm_eps))
            act = str(activation).lower()
            if act == "sigmoid":
                gate = torch.sigmoid(z_vec)
            elif act in ("silu", "swish"):
                gate = F.silu(z_vec)
            else:
                raise ValueError(f"Unsupported activation: {activation!r}")
            y = (o * rstd) * nw_f[None, :] * gate
        else:
            y = o
        out[b_idx].copy_(y.reshape(v_dim).to(out.dtype))

    return out
