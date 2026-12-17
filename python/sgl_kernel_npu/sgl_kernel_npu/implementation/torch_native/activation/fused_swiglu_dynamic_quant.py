"""Independent PyTorch reference for fused full-row SwiGLU + dynamic INT8 quant."""

import torch
import torch.nn.functional as F

_MIN_HALF_WIDTH = 128
_MAX_HALF_WIDTH = 18432
_SCALE_FLOOR = 1e-12


def _to_device(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    if tensor.device == device:
        return tensor
    if tensor.element_size() == 1:
        return tensor.contiguous().view(torch.uint8).to(device).view(tensor.dtype)
    return tensor.to(device)


def fused_swiglu_dynamic_quant(x: torch.Tensor):
    if x.requires_grad:
        raise ValueError("x must not require gradients")
    if x.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f"x must have dtype bfloat16 or float16, got {x.dtype}")
    if x.ndim < 2:
        raise ValueError(
            f"x must have at least 2 dimensions [..., 2 * C], got {x.ndim}D"
        )
    if not x.is_contiguous():
        raise ValueError("x must be contiguous")

    full_width = x.shape[-1]
    if full_width <= 0 or (full_width & 1) != 0:
        raise ValueError(
            f"last dimension of x must be positive and even, got {full_width}"
        )
    half_width = full_width // 2
    if (
        half_width < _MIN_HALF_WIDTH
        or half_width > _MAX_HALF_WIDTH
        or (half_width % _MIN_HALF_WIDTH) != 0
    ):
        raise ValueError(
            f"output hidden width C = x.shape[-1] // 2 must be a multiple of {_MIN_HALF_WIDTH} in [{_MIN_HALF_WIDTH}, {_MAX_HALF_WIDTH}], got {half_width}"
        )

    out_shape = (*x.shape[:-1], half_width)
    scale_shape = x.shape[:-1]
    if x.numel() == 0:
        return (
            torch.empty(out_shape, dtype=torch.int8, device=x.device),
            torch.empty(scale_shape, dtype=torch.float32, device=x.device),
        )

    x_cpu = x.detach().cpu().float().reshape(-1, full_width)
    gate, up = x_cpu.chunk(2, dim=-1)
    act = F.silu(gate) * up

    row_max = act.abs().amax(dim=-1)
    scale = torch.where(
        row_max > _SCALE_FLOOR,
        row_max / 127.0,
        torch.full_like(row_max, _SCALE_FLOOR),
    )
    inv_scale = torch.where(
        row_max > _SCALE_FLOOR,
        127.0 / row_max,
        torch.zeros_like(row_max),
    )
    quantized = (
        (act * inv_scale.unsqueeze(-1))
        .to(torch.float16)
        .float()
        .round()
        .clamp(-127.0, 127.0)
        .to(torch.int8)
        .reshape(out_shape)
    )
    return _to_device(quantized, x.device), scale.reshape(scale_shape).to(x.device)
