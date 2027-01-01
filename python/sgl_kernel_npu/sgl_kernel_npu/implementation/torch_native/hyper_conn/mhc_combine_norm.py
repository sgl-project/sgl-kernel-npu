"""Eager mHC reference with separate residual and fold rounding points."""

import torch


def mhc_combine_norm(residual, pre, norm_weight, layer_output, post, comb, eps):
    if not residual.numel():
        updated = residual if layer_output is None else torch.empty_like(residual)
        return updated, residual.new_empty((0, residual.shape[-1]))
    updated = residual
    if layer_output is not None:
        mixed = post.unsqueeze(-1) * layer_output.float().unsqueeze(1)
        for source in range(4):
            mixed = (
                mixed + comb[:, source, :, None] * residual[:, source, None, :].float()
            )
        updated = mixed.to(torch.bfloat16)
    folded = (pre.unsqueeze(-1) * updated.float()).sum(1).to(torch.bfloat16).float()
    inv_rms = torch.rsqrt(folded.square().mean(-1, keepdim=True) + eps)
    return updated, (folded * inv_rms * norm_weight.float()).to(torch.bfloat16)
