# SPDX-License-Identifier: MIT
# Source: TileKernels/tile_kernels/torch/cast.py and tile_kernels/quant/common.py (MIT).
"""Pure-PyTorch FP8/FP4 quantization reference for KV-cache operators.

This is an independent reference with no ``tile_kernels`` imports. It ports
TileKernels' PyTorch cast/cast_back math and fixes the packed UE8M0 layout to
the Ascend contract (pack factor 2, ``PLATFORM.fp8_sf_type`` storage, no TMA
padding).
"""

import torch
import torch.nn.functional as F

from ...utils.kv_cache_layout import PLATFORM, KVCacheFormat, KVCacheTensors

FLOAT4_E2M1_MAX = 6.0
FLOAT8E4M3_MAX = 448.0
FLOAT8E4M3_MIN_POSITIVE = 2**-9
FP8_AMAX_MARGIN = 1e-4
FP4_AMAX_MARGIN = FLOAT4_E2M1_MAX * (2**-126)

_PACK_FACTOR = PLATFORM.fp8_sf_type.itemsize


def align(x: int, align: int) -> int:
    return (x + align - 1) // align * align


def get_max_quant_val(dtype: torch.dtype) -> float:
    max_quant_by_dtype = {
        torch.int8: FLOAT4_E2M1_MAX,
        torch.float8_e4m3fn: FLOAT8E4M3_MAX,
    }
    if dtype not in max_quant_by_dtype:
        raise ValueError(f"Unsupported quantized dtype {dtype}")
    return max_quant_by_dtype[dtype]


def _clamp_min_for(fmt: str, use_e4m3_sf: bool) -> float:
    if fmt == "e4m3":
        return FLOAT8E4M3_MAX * (2**-9) if use_e4m3_sf else FP8_AMAX_MARGIN
    if fmt == "e2m1":
        return FLOAT4_E2M1_MAX * (2**-9) if use_e4m3_sf else FP4_AMAX_MARGIN
    raise ValueError(f"Unsupported quant fmt {fmt}")


def transform_sf(sf: torch.Tensor, *, sf_col_pack: bool = False) -> torch.Tensor:
    """Decode a scale-factor tensor to float32 values."""
    if sf.dtype == torch.float32:
        return sf
    if sf.dtype == torch.float8_e4m3fn:
        return sf.float()
    if sf.dtype != PLATFORM.fp8_sf_type:
        raise ValueError(f"Unsupported scale dtype {sf.dtype}")
    num_rows, num_cols = sf.shape
    sf = sf.contiguous()
    if sf.stride(-1) != 1:
        sf = sf.as_strided(size=sf.shape, stride=(sf.shape[-1], 1))
    sf = sf.view(torch.uint8).to(torch.int32)
    sf = (sf << 23).view(torch.float32)
    if sf_col_pack:
        sf = (
            sf.view(num_rows, num_cols, _PACK_FACTOR)
            .permute(0, 2, 1)
            .reshape(num_rows * _PACK_FACTOR, num_cols)
        )
    return sf


def convert_to_e2m1_bits(quant_tensor: torch.Tensor) -> torch.Tensor:
    """FP4 round-to-nearest-even, with spacing 0.5, 1 and 2 in its three ranges."""
    magnitude = torch.nan_to_num(quant_tensor.abs(), nan=6.0, posinf=6.0).clamp(max=6.0)
    code = torch.where(
        magnitude < 2,
        (magnitude * 2).round(),
        torch.where(
            magnitude < 4, magnitude.round() + 2, (magnitude * 0.5).round() + 4
        ),
    ).to(torch.uint8)
    return code | (torch.signbit(quant_tensor).to(torch.uint8) * 8)


def unpack_from_e2m1fn_x2(
    x: torch.Tensor, out_dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """Decode packed int8/uint8 E2M1 pairs to ``out_dtype``."""
    if x.dtype not in (torch.int8, torch.uint8):
        raise ValueError(f"x must be int8 or uint8, got {x.dtype}")
    if x.ndim == 0:
        raise ValueError(
            "x must have at least 1 dimension so the last dim can be doubled"
        )

    lo = (x & 0x0F).to(torch.int16)
    hi = ((x >> 4) & 0x0F).to(torch.int16)

    def decode_fp4_e2m1(n: torch.Tensor) -> torch.Tensor:
        # n in [0..15], layout: s(1) | e(2) | m(1)
        s = (n >> 3) & 0x1
        e = (n >> 1) & 0x3
        m = n & 0x1

        sign = torch.where(
            s == 1,
            torch.tensor(-1.0, device=n.device),
            torch.tensor(1.0, device=n.device),
        )
        bias = 1
        sub = (m.to(torch.float32) * 0.5) * (2.0 ** (1 - bias))
        norm = (1.0 + m.to(torch.float32) * 0.5) * torch.pow(
            torch.tensor(2.0, device=n.device),
            (e - bias).to(torch.float32),
        )
        val = torch.where(e == 0, sub, norm)
        return (val * sign).to(out_dtype)

    flo = decode_fp4_e2m1(lo)
    fhi = decode_fp4_e2m1(hi)
    return torch.stack([flo, fhi], dim=-1).reshape(*x.shape[:-1], x.shape[-1] * 2)


def cast(
    x: torch.Tensor,
    fmt: str,
    block_size: tuple[int, int] = (32, 32),
    sf: torch.Tensor | None = None,
    *,
    round_sf: bool = False,
    use_tma_aligned_col_major_sf: bool = False,
    use_packed_ue8m0: bool = False,
    use_e4m3_sf: bool = False,
    native_mx_ceil: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Cast a 2D tensor to FP8/FP4 with 2D block-shared scales (pure PyTorch).

    Returns ``(quantized, sf)`` unless ``sf`` is supplied, in which case only
    the quantized tensor is returned. ``native_mx_ceil`` selects the native
    Ascend CEIL E4M3 scale path for UE8M0 group-32 e4m3 casts.
    """
    if use_packed_ue8m0 and not round_sf:
        raise ValueError("use_packed_ue8m0 requires round_sf=True")
    if round_sf and use_e4m3_sf:
        raise ValueError("round_sf and use_e4m3_sf are mutually exclusive")
    if x.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"x must be bfloat16 or float32, got {x.dtype}")
    if x.ndim != 2:
        raise ValueError("Only 2D tensors are supported for 2D blocking.")
    h, w = x.shape
    bh, bw = block_size
    pack_sf_along_m = use_packed_ue8m0 and bw == 1
    if fmt not in ("e2m1", "e4m3"):
        raise ValueError(f"Unsupported quant fmt {fmt}")
    out_dtype = {"e2m1": torch.int8, "e4m3": torch.float8_e4m3fn}[fmt]
    max_quant_val = get_max_quant_val(out_dtype)
    is_fp4 = out_dtype == torch.int8
    device = x.device

    if native_mx_ceil and not (
        not is_fp4
        and fmt == "e4m3"
        and round_sf
        and use_packed_ue8m0
        and not use_tma_aligned_col_major_sf
        and bw == 32
    ):
        raise ValueError(
            "native_mx_ceil requires e4m3, round_sf, packed UE8M0 and group size 32"
        )

    if h == 0:
        out_w = w // 2 if is_fp4 else w
        out_weight = torch.empty((0, out_w), dtype=out_dtype, device=device)
        if sf is not None:
            return out_weight
        sf_h = 0
        dq_sf_dtype = torch.float32
        sf_w = (w + bw - 1) // bw
        if use_packed_ue8m0:
            dq_sf_dtype = PLATFORM.fp8_sf_type
            if pack_sf_along_m:
                sf_h = align(sf_h, _PACK_FACTOR) // _PACK_FACTOR
            else:
                sf_w = align(sf_w, _PACK_FACTOR) // _PACK_FACTOR
        elif use_e4m3_sf:
            dq_sf_dtype = torch.float8_e4m3fn
        if use_tma_aligned_col_major_sf:
            dq_sf = torch.empty((sf_w, sf_h), dtype=dq_sf_dtype, device=device).T
        else:
            dq_sf = torch.empty((sf_h, sf_w), dtype=dq_sf_dtype, device=device)
        return out_weight, dq_sf

    if is_fp4 and w % 2 != 0:
        raise ValueError("For mxfp4, the width must be even for packing.")

    pad_h = (bh - h % bh) % bh
    pad_w = (bw - w % bw) % bw
    padded_src = F.pad(x.to(torch.float32), (0, pad_w, 0, pad_h))
    valid_mask = F.pad(torch.ones_like(x, dtype=torch.bool), (0, pad_w, 0, pad_h))
    ph, pw = padded_src.shape

    if sf is None:
        reshaped_for_max = (
            padded_src.view(ph // bh, bh, pw // bw, bw)
            .permute(0, 2, 1, 3)
            .reshape(ph // bh, pw // bw, -1)
        )
        reshaped_mask = (
            valid_mask.view(ph // bh, bh, pw // bw, bw)
            .permute(0, 2, 1, 3)
            .reshape(ph // bh, pw // bw, -1)
        )
        abs_f = torch.abs(reshaped_for_max)
        abs_f = torch.where(
            reshaped_mask,
            abs_f,
            torch.tensor(-1.0, device=device, dtype=abs_f.dtype),
        )
        max_val, _ = abs_f.max(dim=-1, keepdim=True)
        if native_mx_ceil:
            bits = max_val.view(torch.int32)
            mantissa = bits & 0x007FFFFF
            exponent = (bits >> 23) - 8
            exponent = torch.where(mantissa > 0x00600000, exponent + 1, exponent)
            exponent = exponent.clamp_min(0)
            quant_sf = ((254 - exponent) << 23).view(torch.float32)
            ds_int_rounded = exponent << 23
        else:
            max_clamp_min = _clamp_min_for(fmt, use_e4m3_sf)
            max_val = torch.clamp(max_val, min=max_clamp_min)
            if max_val.dtype != torch.float32:
                raise ValueError("Internal scale computation must stay float32")
            max_quant_val_expanded = torch.full_like(
                max_val, max_quant_val, dtype=torch.float32
            )
            dequant_sf = max_val / max_quant_val_expanded
            ds_int = dequant_sf.view(torch.int32)
            if round_sf:
                ds_int_rounded = (ds_int + 0x007FFFFF) & 0x7F800000
                dequant_sf_rounded = ds_int_rounded.view(torch.float32)
                quant_sf = torch.where(
                    dequant_sf_rounded == 0,
                    torch.tensor(0.0, device=device),
                    1.0 / dequant_sf_rounded,
                )
            else:
                ds_int_rounded = ds_int
                if use_e4m3_sf:
                    dequant_sf_e4m3 = dequant_sf.to(torch.float8_e4m3fn).to(
                        torch.float32
                    )
                    quant_sf = torch.where(
                        ds_int_rounded == 0,
                        torch.tensor(0.0, device=device),
                        1.0 / dequant_sf_e4m3,
                    )
                else:
                    quant_sf = torch.where(
                        ds_int_rounded == 0,
                        torch.tensor(0.0, device=device),
                        max_quant_val_expanded / max_val,
                    )
    else:
        if use_packed_ue8m0 or use_tma_aligned_col_major_sf:
            raise ValueError(
                "Explicit sf does not support packed UE8M0 or TMA-aligned scales"
            )
        if native_mx_ceil:
            raise ValueError("native_mx_ceil requires computing scales from x")
        expected_sf_shape = (ph // bh, pw // bw)
        if sf.ndim != 2:
            raise ValueError(f"sf must be 2D, got {sf.ndim}D")
        if tuple(sf.shape) != expected_sf_shape:
            raise ValueError(
                f"sf shape mismatch: expected {expected_sf_shape}, "
                f"got {tuple(sf.shape)}"
            )
        quant_sf = sf.float().reciprocal().unsqueeze(-1)

    padded_src_view = padded_src.view(ph // bh, bh, pw // bw, bw)
    quant_sf_view = quant_sf.view(ph // bh, 1, pw // bw, 1)
    if padded_src_view.dtype != torch.float32 or quant_sf_view.dtype != torch.float32:
        raise ValueError("Internal quantization buffers must be float32")
    quant_tensor = (padded_src_view * quant_sf_view).reshape(ph, pw)[:h, :w]

    if not is_fp4:
        quant_tensor = torch.clamp(quant_tensor, -max_quant_val, max_quant_val)
        out_weight = quant_tensor.to(out_dtype)
    else:
        e2m1_value = convert_to_e2m1_bits(quant_tensor)
        e2m1_value = e2m1_value.view(h, w // 2, 2)
        out_weight = e2m1_value[..., 0] | (e2m1_value[..., 1] * 16)
        out_weight = out_weight.view(torch.int8)

    if sf is not None:
        return out_weight

    ds_int_rounded = ds_int_rounded.squeeze(-1)
    # Ascend col-major scale factors need only the layout transform, no padding.
    tma_alignment = 1
    pack_factor = _PACK_FACTOR
    pad_h = (
        align(
            ds_int_rounded.shape[0],
            pack_factor if pack_sf_along_m else tma_alignment,
        )
        - ds_int_rounded.shape[0]
    )
    pad_w = (
        align(
            ds_int_rounded.shape[1],
            pack_factor if use_packed_ue8m0 and not pack_sf_along_m else 1,
        )
        - ds_int_rounded.shape[1]
    )
    ds_int_rounded_padded = F.pad(ds_int_rounded, (0, pad_w, 0, pad_h))
    if use_packed_ue8m0:
        if pack_sf_along_m:
            if use_tma_aligned_col_major_sf:
                raise ValueError("Packed UE8M0 cannot use TMA-aligned col-major scales")
            ue8 = (ds_int_rounded_padded >> 23).to(torch.uint8)
            dq_sf = (
                ue8.view(ue8.shape[0] // pack_factor, pack_factor, ue8.shape[1])
                .permute(0, 2, 1)
                .contiguous()
                .view(PLATFORM.fp8_sf_type)
                .view(ue8.shape[0] // pack_factor, ue8.shape[1])
            )
        else:
            dq_sf = (
                (ds_int_rounded_padded >> 23).to(torch.uint8).view(PLATFORM.fp8_sf_type)
            )
    elif use_e4m3_sf:
        dq_sf = ds_int_rounded_padded.view(torch.float32).to(torch.float8_e4m3fn)
    else:
        dq_sf = ds_int_rounded_padded.view(torch.float32)
    if use_tma_aligned_col_major_sf:
        dq_sf = dq_sf.T.contiguous()
        # [1,512].T is already contiguous, so .contiguous() won't set stride[1]
        # to 1; force it.
        dq_sf = dq_sf.as_strided(dq_sf.shape, (dq_sf.shape[1], 1))
        dq_sf = dq_sf.T[: ds_int_rounded.shape[0], :]
    return out_weight, dq_sf


def cast_back(
    x: tuple[torch.Tensor, torch.Tensor],
    fmt: str = "bf16",
    block_size: tuple[int, int] = (32, 32),
) -> torch.Tensor:
    """Dequantize an FP8/FP4 tensor pair to BF16 or FP32 (pure PyTorch)."""
    input_tensor, input_sf = x
    if input_tensor.dtype not in (torch.float8_e4m3fn, torch.int8):
        raise ValueError(
            f"input tensor must be float8_e4m3fn or int8, got {input_tensor.dtype}"
        )
    sf_col_pack = input_sf.dtype == PLATFORM.fp8_sf_type and block_size[1] == 1
    input_sf = transform_sf(input_sf, sf_col_pack=sf_col_pack)
    input_sf = input_sf.repeat_interleave(block_size[0], dim=0).repeat_interleave(
        block_size[1], dim=1
    )
    input_tensor = (
        unpack_from_e2m1fn_x2(input_tensor)
        if input_tensor.dtype == torch.int8
        else input_tensor.to(torch.float32)
    )
    input_sf = input_sf[: input_tensor.shape[0], : input_tensor.shape[1]]
    out = input_tensor * input_sf
    return out.to(dtype=torch.float32 if fmt == "fp32" else torch.bfloat16)


def per_token_cast_ref(
    x: torch.Tensor,
    fmt: str,
    num_per_channels: int,
    *,
    round_sf: bool = False,
    use_tma_aligned_col_major_sf: bool = False,
    use_packed_ue8m0: bool = False,
    use_e4m3_sf: bool = False,
    native_mx_ceil: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token quantization helper matching TileKernels' per-token reference."""
    return cast(
        x,
        fmt,
        block_size=(1, num_per_channels),
        round_sf=round_sf,
        use_tma_aligned_col_major_sf=use_tma_aligned_col_major_sf,
        use_packed_ue8m0=use_packed_ue8m0,
        use_e4m3_sf=use_e4m3_sf,
        native_mx_ceil=native_mx_ceil,
    )


def per_token_cast_back_ref(
    data: torch.Tensor,
    sf: torch.Tensor,
    num_per_channels: int,
    fmt: str = "bf16",
) -> torch.Tensor:
    """Per-token dequantization helper matching TileKernels' reference."""
    return cast_back((data, sf), fmt, block_size=(1, num_per_channels))


def per_token_cast_and_cast_back_ref(
    x: torch.Tensor,
    fmt: str,
    num_per_channels: int,
    round_sf: bool = False,
    native_mx_ceil: bool = False,
) -> torch.Tensor:
    """Per-token quantize/dequantize round trip returning BF16."""
    data, sf = per_token_cast_ref(
        x,
        fmt,
        num_per_channels,
        round_sf=round_sf,
        native_mx_ceil=native_mx_ceil,
    )
    return per_token_cast_back_ref(data, sf, num_per_channels)


def ref_cast_from_bf16(x: torch.Tensor, layout: KVCacheFormat) -> KVCacheTensors:
    """Reference cast from BF16 values to quantized values and scales."""
    if x.dtype != torch.bfloat16 or x.shape[-1] != layout.num_elements:
        raise ValueError(
            f"x must be bfloat16 with last dimension {layout.num_elements}, "
            f"got dtype={x.dtype}, shape={tuple(x.shape)}"
        )
    leading_shape = x.shape[:-1]
    quantized_input = x.reshape(-1, layout.quantized_elements)
    if layout.quantized_dtype == "e2m1" and layout.sf_format == "e4m3":
        if layout.elements_per_sf != 16:
            raise ValueError("e2m1 e4m3-scale layout requires 16 elements per scale")
        rows, dim = quantized_input.shape
        blocks = quantized_input.float().view(rows, dim // 16, 16)
        amax = (
            blocks.abs()
            .amax(dim=-1)
            .clamp_min(FLOAT8E4M3_MIN_POSITIVE * FLOAT4_E2M1_MAX)
        )
        sf_data = (
            (amax * (1.0 / FLOAT4_E2M1_MAX))
            .clamp_max(FLOAT8E4M3_MAX)
            .to(torch.float8_e4m3fn)
        )
        quantized_data = cast(
            quantized_input, "e2m1", block_size=(1, 16), sf=sf_data.float()
        )
    else:
        quantized_data, sf_data = cast(
            quantized_input,
            layout.quantized_dtype,
            block_size=(1, layout.elements_per_sf),
            round_sf=True,
            use_tma_aligned_col_major_sf=layout.quantized_dtype == "e2m1"
            and not layout.do_cast,
            use_packed_ue8m0=layout.sf_format == "ue8m0",
        )
    quantized_data = quantized_data.reshape(*leading_shape, quantized_data.shape[-1])
    sf_data = sf_data.reshape(*leading_shape, sf_data.shape[-1])
    return KVCacheTensors(quantized_data, sf_data, None)


def ref_cast_to_bf16(data: KVCacheTensors, layout: KVCacheFormat) -> torch.Tensor:
    """Reference cast from quantized values and scales back to BF16."""
    quantized_data = data.quantized_data
    sf_data = data.sf_data
    if quantized_data.shape[-1] != layout.quantized_bytes:
        raise ValueError(
            f"quantized data width must be {layout.quantized_bytes}, "
            f"got {quantized_data.shape[-1]}"
        )
    if quantized_data.shape[:-1] != sf_data.shape[:-1]:
        raise ValueError("quantized data and scale leading shapes must match")
    leading_shape = quantized_data.shape[:-1]
    quantized_bf16 = cast_back(
        (
            quantized_data.reshape(-1, quantized_data.shape[-1]),
            sf_data.reshape(-1, sf_data.shape[-1]),
        ),
        "bf16",
        block_size=(1, layout.elements_per_sf),
    ).reshape(*leading_shape, layout.quantized_elements)
    if data.bf16_data is not None:
        raise ValueError("ref_cast_to_bf16 expects quantized data without bf16_data")
    return quantized_bf16


__all__ = [
    "FLOAT4_E2M1_MAX",
    "FLOAT8E4M3_MAX",
    "FLOAT8E4M3_MIN_POSITIVE",
    "FP4_AMAX_MARGIN",
    "FP8_AMAX_MARGIN",
    "align",
    "cast",
    "cast_back",
    "convert_to_e2m1_bits",
    "get_max_quant_val",
    "per_token_cast_and_cast_back_ref",
    "per_token_cast_back_ref",
    "per_token_cast_ref",
    "ref_cast_from_bf16",
    "ref_cast_to_bf16",
    "transform_sf",
    "unpack_from_e2m1fn_x2",
]
