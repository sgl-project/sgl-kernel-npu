"""Independent eager FP32 reference for hyper_conn.mhc_pre (SGLang semantics)."""

import torch
import torch.nn.functional as F


def mhc_pre(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float | None = None,
    eps_outside_sqrt: bool = False,
):
    """Compute (post_mix, comb_mix, layer_input) without vendor kernels."""
    num_tokens, hc_mult, hidden = residual.shape
    if num_tokens == 0:
        return (
            torch.empty((0, hc_mult, 1), dtype=torch.float32, device=residual.device),
            torch.empty(
                (0, hc_mult, hc_mult), dtype=torch.float32, device=residual.device
            ),
            torch.empty((0, hidden), dtype=torch.bfloat16, device=residual.device),
        )

    x_flat = residual.flatten(1).float()
    mean_sq = x_flat.square().mean(-1, keepdim=True)
    if eps_outside_sqrt:
        rms = 1.0 / (mean_sq.sqrt() + rms_eps)
    else:
        rms = torch.rsqrt(mean_sq + rms_eps)
    mixes = F.linear(x_flat, fn) * rms

    n = hc_mult
    pre_raw = mixes[:, :n]
    post_raw = mixes[:, n : 2 * n]
    comb_raw = mixes[:, 2 * n :].view(num_tokens, n, n)
    pre = torch.sigmoid(pre_raw * hc_scale[0] + hc_base[:n]) + hc_pre_eps
    post = hc_post_mult_value * torch.sigmoid(
        post_raw * hc_scale[1] + hc_base[n : 2 * n]
    )
    comb = comb_raw * hc_scale[2] + hc_base[2 * n :].view(n, n)

    comb = comb.softmax(-1) + hc_sinkhorn_eps
    comb = comb / (comb.sum(-2, keepdim=True) + hc_sinkhorn_eps)
    for _ in range(sinkhorn_repeat - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + hc_sinkhorn_eps)
        comb = comb / (comb.sum(-2, keepdim=True) + hc_sinkhorn_eps)

    layer_input = (pre.unsqueeze(-1) * residual.float()).sum(dim=1)
    if norm_weight is not None:
        layer_input = layer_input.to(torch.bfloat16).float()
        rsqrt = torch.rsqrt(layer_input.square().mean(-1, keepdim=True) + norm_eps)
        layer_input = (layer_input * rsqrt * norm_weight.to(torch.bfloat16).float()).to(
            torch.bfloat16
        )
    else:
        layer_input = layer_input.to(residual.dtype)
    return post.unsqueeze(-1), comb, layer_input
