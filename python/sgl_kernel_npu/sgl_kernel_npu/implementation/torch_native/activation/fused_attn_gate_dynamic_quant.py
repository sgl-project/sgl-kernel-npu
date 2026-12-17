"""Independent PyTorch reference for fused attention sigmoid gate + dynamic INT8 quant."""

import torch

_MAX_WIDTH = 8192
_SCALE_FLOOR = 1e-12


def _to_device(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    if tensor.device == device:
        return tensor
    if tensor.element_size() == 1:
        return tensor.contiguous().view(torch.uint8).to(device).view(tensor.dtype)
    return tensor.to(device)


def fused_attn_gate_dynamic_quant(attn_out: torch.Tensor, gate: torch.Tensor):
    if attn_out.device != gate.device:
        raise ValueError("attn_out and gate must reside on the same device")
    if attn_out.requires_grad or gate.requires_grad:
        raise ValueError("inputs must not require gradients")
    if attn_out.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(
            f"attn_out must have dtype bfloat16 or float16, got {attn_out.dtype}"
        )
    if gate.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f"gate must have dtype bfloat16 or float16, got {gate.dtype}")
    if attn_out.ndim not in (2, 3) or gate.ndim not in (2, 3):
        raise ValueError(
            f"attn_out and gate must be 2D or 3D tensors, got {attn_out.ndim}D and {gate.ndim}D"
        )
    if not attn_out.is_contiguous():
        raise ValueError("attn_out must be contiguous")

    rows = attn_out.shape[0]
    if gate.shape[0] != rows:
        raise ValueError(
            f"attn_out and gate must share leading row count, got {rows} vs {gate.shape[0]}"
        )
    width = (
        attn_out.shape[1]
        if attn_out.ndim == 2
        else attn_out.shape[1] * attn_out.shape[2]
    )
    if width <= 0 or width > _MAX_WIDTH or (width & 31) != 0:
        raise ValueError(
            f"flattened row width must be a positive multiple of 32 up to {_MAX_WIDTH}, got {width}"
        )
    gate_width = gate.shape[1] if gate.ndim == 2 else gate.shape[1] * gate.shape[2]
    if gate_width != width:
        raise ValueError(
            f"gate flattened width {gate_width} must match attn_out width {width}"
        )
    if attn_out.ndim == 3 and gate.ndim == 3 and attn_out.shape != gate.shape:
        raise ValueError(
            f"3D attn_out and 3D gate shapes must match, got {tuple(attn_out.shape)} vs {tuple(gate.shape)}"
        )

    if rows == 0:
        return (
            torch.empty((0, width), dtype=torch.int8, device=attn_out.device),
            torch.empty((0,), dtype=torch.float32, device=attn_out.device),
        )

    attn_f = attn_out.detach().cpu().float().reshape(rows, width)
    gate_f = gate.detach().cpu().float().reshape(rows, width)
    gated = attn_f * torch.sigmoid(gate_f)

    row_max = gated.abs().amax(dim=-1)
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
        (gated * inv_scale.unsqueeze(-1))
        .to(torch.float16)
        .float()
        .round()
        .clamp(-127.0, 127.0)
        .to(torch.int8)
    )
    return _to_device(quantized, attn_out.device), scale.to(attn_out.device)
