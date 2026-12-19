"""Reference for FP32 per-copy normalization and signed-root gating."""

import torch

from ...utils.device_utils import is_arch35


def engram_gate(
    residual,
    key_value,
    query_weight,
    key_weight,
    eps,
    clamp_value,
    query,
    input_ids,
    image_token_id,
):
    if not residual.numel():
        return torch.empty_like(residual)
    copies, width = residual.shape[1:]
    keys, value = key_value.split([copies * width, width], dim=-1)
    keys = keys.float().reshape_as(residual)
    projected = query.float()
    weight = query_weight.float() * key_weight.float()
    inv_rms = torch.rsqrt(projected.square().mean(-1) + eps) * torch.rsqrt(
        keys.square().mean(-1) + eps
    )
    dot = (projected * weight * keys).sum(-1) * inv_rms * width**-0.5
    magnitude = dot.abs().clamp_min(clamp_value).sqrt()
    negative = dot < 0 if is_arch35() else dot.view(torch.int32) < 0
    gate = torch.sigmoid(torch.where(negative, -magnitude, magnitude))
    output = (residual.float() + gate.unsqueeze(-1) * value.float().unsqueeze(1)).to(
        residual.dtype
    )
    if input_ids is not None:
        output = torch.where(
            (input_ids == image_token_id)[:, None, None], residual, output
        )
    return output
