"""Independent CPU/PyTorch reference for block-16 E4M3FN-scaled FP4 KV fake quantization."""

import torch

_FP8_MAX = 448.0
_FP4_MAX = 6.0
_MIN_SCALE = 2.0**-9


def _round_fp4(x: torch.Tensor) -> torch.Tensor:
    magnitude = x.abs()
    step = torch.where(magnitude < 2.0, 0.5, torch.where(magnitude < 4.0, 1.0, 2.0))
    return torch.round(magnitude / step) * step * torch.sign(x)


def _round_e4m3fn_positive(scale: torch.Tensor) -> torch.Tensor:
    """Bit-exact IEEE FP8 E4M3FN round-to-nearest-even for positive FP32 in [2^-9, 448]."""
    sub = torch.round(scale * 512.0) * (1.0 / 512.0)
    bits = scale.contiguous().view(torch.int32)
    lsb = (bits >> 20) & 1
    rounded = ((bits + 0x7FFFF + lsb) & -0x100000).view(torch.float32)
    norm = rounded.clamp(max=_FP8_MAX)
    return torch.where(scale < (1.0 / 64.0), sub, norm)


def fake_quant_compressed_kv(x: torch.Tensor) -> torch.Tensor:
    """Block-16 FP4 E2M1 round-trip with per-block E4M3FN scale."""
    if x.numel() == 0:
        return torch.empty_like(x)
    blocks = x.float().unflatten(-1, (-1, 16))
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    scale = (amax * (1.0 / _FP4_MAX)).clamp(min=_MIN_SCALE, max=_FP8_MAX)
    scale = _round_e4m3fn_positive(scale)
    scaled = (blocks / scale).clamp(-_FP4_MAX, _FP4_MAX)
    deq = _round_fp4(scaled) * scale
    return deq.flatten(-2).to(x.dtype)


def fake_quant_compressed_kv_pair(
    k: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return fake_quant_compressed_kv(k), fake_quant_compressed_kv(v)
