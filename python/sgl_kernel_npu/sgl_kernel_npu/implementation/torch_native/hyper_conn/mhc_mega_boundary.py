"""Independent eager reference for the fused mHC boundary operator."""

import torch

from .mhc_post_dpskv4 import mhc_post_dpskv4
from .mhc_pre_dpskv4 import mhc_pre_dpskv4


def mhc_mega_boundary(
    x,
    residual,
    pre,
    post,
    comb,
    fn,
    scale,
    base,
    weight,
    rms_eps,
    hc_eps,
    norm_eps,
    sinkhorn_iters,
):
    updated = mhc_post_dpskv4(x, residual, post, comb)
    mixed, next_post, next_comb, next_pre = mhc_pre_dpskv4(
        updated,
        fn,
        scale,
        base,
        residual.shape[1],
        sinkhorn_iters,
        hc_eps,
        rms_eps,
        pre_mix=pre,
    )
    normalized = (
        mixed.float()
        * torch.rsqrt(mixed.float().square().mean(-1, keepdim=True) + norm_eps)
        * weight.float()
    ).to(x.dtype)
    return updated, normalized, (next_pre, next_post, next_comb)
