"""Independent tensorized reference for fused_hc_head."""

import torch
import torch.nn.functional as F


def fused_hc_head(
    x: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    norm_eps: float,
    hc_eps: float,
    eps_outside_sqrt: bool = False,
) -> torch.Tensor:
    """RMS over all streams, HC projection, sigmoid gate, weighted reduction."""
    num_tokens, hc_mult, hidden = x.shape
    if num_tokens == 0:
        return x.new_empty((0, hidden))

    x32 = x.float()
    flat = x32.reshape(num_tokens, hc_mult * hidden)
    mean_sq = flat.square().mean(dim=-1, keepdim=True)
    if eps_outside_sqrt:
        inv_rms = 1.0 / (mean_sq.sqrt() + norm_eps)
    else:
        inv_rms = torch.rsqrt(mean_sq + norm_eps)

    scale = hc_scale.float().reshape(())
    mix = F.linear(flat, hc_fn.float()) * inv_rms
    gate = torch.sigmoid(mix * scale + hc_base.float()) + hc_eps
    output = (gate.unsqueeze(-1) * x32).sum(dim=1)
    return output.to(x.dtype)
