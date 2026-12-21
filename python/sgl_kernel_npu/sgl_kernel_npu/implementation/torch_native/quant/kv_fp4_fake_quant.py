"""Device-local PyTorch reference for compressed KV fake quantization."""

import torch


def round_trip(x):
    blocks = x.float().reshape(-1, 16)
    peak = blocks.abs().amax(dim=1, keepdim=True)
    raw = (peak * (1.0 / 6.0)).clamp(2**-9, 448)
    exponent = (raw.contiguous().view(torch.int32) & 0x7F800000).view(torch.float32)
    step = exponent.clamp_min(2**-6) * 0.125
    scale = torch.round(raw / step) * step
    mag = (blocks.abs() / scale).clamp_max(6)
    grid = torch.where(mag < 2, 0.5, torch.where(mag < 4, 1.0, 2.0))
    result = blocks.sign() * torch.round(mag / grid) * grid * scale
    return result.reshape(x.shape).to(x.dtype)
