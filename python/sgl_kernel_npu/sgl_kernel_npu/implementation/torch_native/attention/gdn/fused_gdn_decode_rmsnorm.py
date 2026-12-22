"""Independent PyTorch reference for 5-in-1 fused GDN decode + gated RMSNorm."""

from typing import Optional

import torch
import torch.nn.functional as F


@torch.no_grad()
def fused_gdn_decode_rmsnorm(
    qkvz: torch.Tensor,
    ba: torch.Tensor,
    conv_weights_t: torch.Tensor,
    conv_states: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_weight: Optional[torch.Tensor],
    nk: int,
    nv: int,
    *,
    scale: Optional[float] = None,
    norm_eps: float = 1e-6,
    activation: str = "silu",
    conv_bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if activation not in ("silu", "swish", "sigmoid"):
        raise ValueError(f"Unsupported activation: {activation}")
    head_dim = 128
    if scale is None:
        scale = head_dim**-0.5
    batch = qkvz.shape[0]
    qkv_dim = (2 * nk + nv) * head_dim
    out = torch.zeros((batch, nv * head_dim), device=qkvz.device, dtype=qkvz.dtype)
    if batch == 0:
        return out

    w_fp32 = conv_weights_t.float()
    b_fp32 = conv_bias.float() if conv_bias is not None else None
    g_ratio = nv // nk
    nw_fp32 = norm_weight.float() if norm_weight is not None else None
    nw_per_head = nw_fp32 is not None and nw_fp32.numel() == nv * head_dim

    for idx in range(batch):
        slot = int(cache_indices[idx].item())
        if slot < 0:
            continue
        x_qkv = qkvz[idx, :qkv_dim]
        hist = conv_states[slot, :3].clone()
        conv_acc = (
            hist[0].float() * w_fp32[0]
            + hist[1].float() * w_fp32[1]
            + hist[2].float() * w_fp32[2]
            + x_qkv.float() * w_fp32[3]
        )
        if b_fp32 is not None:
            conv_acc = conv_acc + b_fp32
        conv_y = F.silu(conv_acc).to(qkvz.dtype).float()

        conv_states[slot, 0].copy_(hist[1])
        conv_states[slot, 1].copy_(hist[2])
        conv_states[slot, 2].copy_(x_qkv)

        q_all = conv_y[: nk * head_dim].view(nk, head_dim)
        k_all = conv_y[nk * head_dim : 2 * nk * head_dim].view(nk, head_dim)
        v_all = conv_y[2 * nk * head_dim : qkv_dim].view(nv, head_dim)
        z_all = qkvz[idx, qkv_dim:].view(nv, head_dim).float()

        b_vec = ba[idx, :nv].float()
        a_vec = ba[idx, nv : 2 * nv].float()

        for hv in range(nv):
            hk = hv // g_ratio
            q = q_all[hk]
            k = k_all[hk]
            q = q / (q.square().sum().sqrt() + 1e-6) * scale
            k = k / (k.square().sum().sqrt() + 1e-6)
            v = v_all[hv]

            gate = -A_log[hv].float().exp() * F.softplus(
                a_vec[hv] + dt_bias[hv].float(), beta=1.0, threshold=20.0
            )
            beta = torch.sigmoid(b_vec[hv])
            s = ssm_states[slot, hv].float()
            s = s * gate.exp()
            pred = (s * k[None, :]).sum(dim=-1)
            delta = (v - pred) * beta
            s = s + delta[:, None] * k[None, :]
            ssm_states[slot, hv].copy_(s.to(ssm_states.dtype))
            o = (s * q[None, :]).sum(dim=-1)

            if nw_fp32 is not None:
                rstd = torch.rsqrt(o.square().mean() + norm_eps)
                nw = nw_fp32[hv * head_dim : (hv + 1) * head_dim] if nw_per_head else nw_fp32
                gate_z = torch.sigmoid(z_all[hv]) if activation == "sigmoid" else F.silu(z_all[hv])
                o = o * rstd * nw * gate_z
            out[idx, hv * head_dim : (hv + 1) * head_dim].copy_(o.to(out.dtype))
    return out
