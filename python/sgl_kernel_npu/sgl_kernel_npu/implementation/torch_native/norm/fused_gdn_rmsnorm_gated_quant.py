"""Independent PyTorch reference for fused GDN gated RMSNorm + dynamic INT8 quant."""

import math

import torch
import torch.nn.functional as F

_HEAD_DIM = 128
_MAX_HEADS = 48
_SCALE_FLOOR = 1e-12
_SUPPORTED_ACTIVATIONS = ("swish", "silu", "sigmoid")


def _to_device(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    if tensor.device == device:
        return tensor
    if tensor.element_size() == 1:
        return tensor.contiguous().view(torch.uint8).to(device).view(tensor.dtype)
    return tensor.to(device)


def fused_gdn_rmsnorm_gated_quant(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    activation: str = "swish",
    in_scale: float = 1.0,
):
    if activation not in _SUPPORTED_ACTIVATIONS:
        raise ValueError(
            f"Unsupported gate activation {activation!r}; expected one of {_SUPPORTED_ACTIVATIONS}"
        )
    if x.device != z.device or x.device != weight.device:
        raise ValueError("x, z, and weight must reside on the same device")
    if x.requires_grad or z.requires_grad or weight.requires_grad:
        raise ValueError("inputs must not require gradients")
    if x.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f"x must have dtype bfloat16 or float16, got {x.dtype}")
    if z.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f"z must have dtype bfloat16 or float16, got {z.dtype}")
    if weight.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError(
            f"weight must have dtype bfloat16, float16, or float32, got {weight.dtype}"
        )
    if x.ndim != 3 or z.ndim != 3 or x.shape != z.shape:
        raise ValueError(
            f"x and z must be matching 3D tensors [rows, num_heads, 128], got {tuple(x.shape)} vs {tuple(z.shape)}"
        )
    rows, num_heads, head_dim = x.shape
    if head_dim != _HEAD_DIM:
        raise ValueError(f"head_dim must be {_HEAD_DIM}, got {head_dim}")
    if num_heads < 2 or num_heads > _MAX_HEADS or (num_heads & 1) != 0:
        raise ValueError(
            f"num_heads must be an even integer in [2, {_MAX_HEADS}], got {num_heads}"
        )
    if weight.ndim != 1 or weight.shape[0] != _HEAD_DIM or not weight.is_contiguous():
        raise ValueError(
            f"weight must be a contiguous 1D tensor of shape [{_HEAD_DIM}]"
        )
    eps_f = float(eps)
    in_scale_f = float(in_scale)
    if not math.isfinite(eps_f) or eps_f < 0.0:
        raise ValueError(f"eps must be finite and non-negative, got {eps}")
    if not math.isfinite(in_scale_f):
        raise ValueError(f"in_scale must be finite, got {in_scale}")

    width = num_heads * head_dim
    if rows == 0:
        return (
            torch.empty((0, width), dtype=torch.int8, device=x.device),
            torch.empty((0,), dtype=torch.float32, device=x.device),
        )

    x_f = x.detach().cpu().float() * in_scale_f
    z_f = z.detach().cpu().float()
    w_f = weight.detach().cpu().float()

    rstd = torch.rsqrt(x_f.square().mean(dim=-1, keepdim=True) + eps_f)
    normed = x_f * rstd * w_f
    gate_val = torch.sigmoid(z_f) if activation == "sigmoid" else F.silu(z_f)
    flat = (normed * gate_val).reshape(rows, width)

    row_max = flat.abs().amax(dim=-1)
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
        (flat * inv_scale.unsqueeze(-1))
        .to(torch.float16)
        .float()
        .round()
        .clamp(-127.0, 127.0)
        .to(torch.int8)
    )
    return _to_device(quantized, x.device), scale.to(x.device)
