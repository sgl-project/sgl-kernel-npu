"""Independent PyTorch reference for compressed-KV FP4 fake quantization."""

import torch

__all__ = ["fake_quant_compressed_kv", "fake_quant_compressed_kv_pair"]

FP8_MAX = 448.0
FP4_MAX = 6.0


def _round_fp4(x: torch.Tensor) -> torch.Tensor:
    magnitude = x.abs()
    step = torch.where(magnitude < 2.0, 0.5, torch.where(magnitude < 4.0, 1.0, 2.0))
    return torch.round(magnitude / step) * step * torch.sign(x)


def fake_quant_compressed_kv(x: torch.Tensor) -> torch.Tensor:
    if x.numel() == 0:
        return x.clone()
    blocks = x.float().unflatten(-1, (-1, 16))
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    scale = (amax * (1.0 / FP4_MAX)).clamp(min=2.0**-9, max=FP8_MAX)
    # Ascend A2/A3 (arch22) lacks native NPU float8_e4m3fn cast; round scales on CPU.
    scale = scale.cpu().to(torch.float8_e4m3fn).float().to(x.device)
    scaled = (blocks / scale).clamp(-FP4_MAX, FP4_MAX)
    deq = _round_fp4(scaled) * scale
    return deq.flatten(-2).to(x.dtype)


def fake_quant_compressed_kv_pair(
    k: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return fake_quant_compressed_kv(k), fake_quant_compressed_kv(v)
