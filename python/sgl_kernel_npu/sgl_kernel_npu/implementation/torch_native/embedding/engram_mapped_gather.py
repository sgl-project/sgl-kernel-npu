"""Independent torch reference for the mapped engram gather operator."""

import torch


def mapped_engram_gather(bases, ids, rows_per_owner, num_rows, dim, group, fp8):
    """Gather and dequantize rows from owner-split uint8 table storage.

    torch_native requires the uint8 storage form of ``bases``; raw int64 base
    addresses are only readable by the triton kernel.
    """
    if ids.ndim != 2:
        raise ValueError("ids must have shape [tokens, cols]")
    if ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("ids must use torch.int32 or torch.int64")
    if not isinstance(bases, torch.Tensor) or bases.dtype != torch.uint8:
        raise TypeError(
            "torch_native requires bases as uint8 storage of shape "
            "[num_owners, rows_per_owner, entry_bytes]"
        )
    if bases.ndim != 3:
        raise ValueError(
            "uint8 bases must have shape [num_owners, rows_per_owner, entry_bytes]"
        )
    if dim <= 0 or dim & (dim - 1) != 0:
        raise ValueError("dim must be a positive power of two")
    if group <= 0 or dim % group != 0:
        raise ValueError("group must divide dim")
    if rows_per_owner <= 0:
        raise ValueError("rows_per_owner must be positive")
    if num_rows < 0:
        raise ValueError("num_rows must be nonnegative")
    entry_bytes = dim + dim // group
    if bases.shape[1] != rows_per_owner or bases.shape[2] != entry_bytes:
        raise ValueError("uint8 bases must match rows_per_owner and entry_bytes")
    if (num_rows + rows_per_owner - 1) // rows_per_owner > bases.shape[0]:
        raise ValueError("uint8 bases must cover num_rows rows")

    src = ids.to(torch.int64)
    valid = (src >= 0) & (src < num_rows)
    src = torch.where(valid, src, torch.zeros_like(src))
    entries = bases[src // rows_per_owner, src % rows_per_owner]
    payload = entries[:, :, :dim]
    scales = entries[:, :, dim:]
    if fp8:
        # torch_npu has no FP8-to-FP32 conversion on this path; decode the
        # E4M3FN bits exactly as the kernel does.
        bits = payload.to(torch.int32)
        exponent = (bits >> 3) & 15
        mantissa = bits & 7
        sign = (bits & 128) << 24
        normal = sign | ((exponent + 120) << 23) | (mantissa << 20)
        subnormal = (mantissa.to(torch.float32) * (2.0**-9)).view(torch.int32) | sign
        value = torch.where(exponent == 0, subnormal, normal).view(torch.float32)
        value = torch.where((bits & 127) == 127, float("nan"), value)
    else:
        value = payload.view(torch.int8).to(torch.float32)
    s32 = scales.to(torch.int32)
    bits = s32 << 23
    bits = torch.where(s32 == 0, torch.full_like(bits, 0x00400000), bits)
    bits = torch.where(s32 == 255, torch.full_like(bits, 0x7FC00000), bits)
    scale = bits.view(torch.float32)
    mixed = value.reshape(*value.shape[:-1], dim // group, group) * scale.unsqueeze(-1)
    mixed = mixed.reshape(*src.shape, dim).to(torch.bfloat16)
    return torch.where(valid.unsqueeze(-1), mixed, torch.zeros_like(mixed))
