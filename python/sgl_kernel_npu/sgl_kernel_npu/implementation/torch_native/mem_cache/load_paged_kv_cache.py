"""Independent Torch reference for load_paged_kv_cache."""

from typing import Optional

import torch

from ...tilelang.mem_cache.load_paged_kv_cache import resolve_paged_kv_format

_FP4_E2M1_LUT = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


def _dequant_rows(raw_rows: torch.Tensor, fmt) -> torch.Tensor:
    n = raw_rows.shape[0]
    val_u8 = raw_rows[:, : fmt.quantized_bytes].contiguous()
    sf_u8 = raw_rows[:, fmt.quantized_bytes : fmt.bytes_per_token].contiguous()

    if fmt.quantized_dtype == "e2m1":
        lut = torch.tensor(_FP4_E2M1_LUT, dtype=torch.float32, device=raw_rows.device)
        lo = lut[(val_u8 & 0x0F).long()]
        hi = lut[((val_u8 >> 4) & 0x0F).long()]
        vals = torch.stack((lo, hi), dim=-1).view(
            n, fmt.num_scales, fmt.elements_per_sf
        )
    else:
        vals = (
            val_u8.view(torch.float8_e4m3fn)
            .float()
            .view(n, fmt.num_scales, fmt.elements_per_sf)
        )

    if fmt.sf_format == "bf16":
        scales = sf_u8.view(torch.bfloat16).float()
    elif fmt.sf_format == "e4m3":
        scales = sf_u8.view(torch.float8_e4m3fn).float()
    else:
        # UE8M0: raw unsigned 8-bit IEEE-754 exponent
        exp_u32 = sf_u8.to(torch.int32) << 23
        scales = exp_u32.view(torch.float32)

    return (vals * scales.unsqueeze(-1)).view(n, fmt.num_elements).to(torch.bfloat16)


def load_paged_kv_cache(
    kv_cache: torch.Tensor,
    load_segments: torch.Tensor,
    total_k: int,
    out: Optional[torch.Tensor] = None,
    *,
    kv_format: str = "auto",
) -> torch.Tensor:
    fmt = resolve_paged_kv_format(kv_cache, kv_format)
    device = load_segments.device
    if out is None:
        out = torch.empty(
            (total_k, fmt.num_elements), dtype=torch.bfloat16, device=device
        )
    if load_segments.shape[0] == 0 or total_k == 0:
        return out

    raw = kv_cache.view(torch.uint8)
    records = raw[:, :, 0, :] if raw.ndim == 4 else raw
    records_cpu = records.cpu()
    segs_cpu = load_segments.cpu().tolist()
    out_cpu = out.cpu()
    for src_block_id, src_begin, src_end, dst_offset in segs_cpu:
        count = src_end - src_begin
        if count <= 0:
            continue
        if src_block_id < 0:
            out_cpu[dst_offset : dst_offset + count].zero_()
        else:
            rows = records_cpu[src_block_id, src_begin:src_end]
            out_cpu[dst_offset : dst_offset + count] = _dequant_rows(rows, fmt)
    out.copy_(out_cpu.to(device))
    return out
