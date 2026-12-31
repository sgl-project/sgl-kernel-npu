# SPDX-License-Identifier: MIT
"""Mapped INT8/FP8 engram lookup with packed E8M0 scales.

Gathers dequantized engram rows through per-owner base addresses: the table
lives in MemFabric-mapped host memory or in device memory, and each owner rank
contributes one base address so a lookup touches only the owning region.

Payload rows hold ``dim`` INT8 bytes or E4M3FN bytes, followed by
``dim // group`` E8M0 scale bytes. E4M3FN is decoded explicitly because A3
has no native FP8 conversion for this mapped-host path; the decode covers
subnormals and the NaN encodings. Scale byte 0 encodes 2**-126 and byte 255
encodes NaN. Ids outside ``[0, num_rows)`` produce zero rows.

``bases`` accepts two forms: an int64 tensor of per-owner base addresses on
the ids device (the mapped-host contract, Triton only), or the uint8 table
storage ``[num_owners, rows_per_owner, entry_bytes]`` (both implementations;
converted to addresses here).

Source: ``sglang.kernels.ops.embeddings.engram_mapped_gather``.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _mapped_engram_kernel(
    bases,
    ids,
    out,
    stride_t,
    stride_h,
    ROWS_PER_OWNER: tl.constexpr,
    NUM_ROWS: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    GROUP: tl.constexpr,
    FP8: tl.constexpr,
):
    row = tl.program_id(0)
    source = tl.load(ids + row // HEADS * stride_t + row % HEADS * stride_h).to(
        tl.int64
    )
    valid = (source >= 0) & (source < NUM_ROWS)
    source = tl.where(valid, source, 0).to(tl.uint32)
    owner = source // ROWS_PER_OWNER
    local = source % ROWS_PER_OWNER
    row_bytes = DIM + DIM // GROUP
    address = tl.load(bases + owner).to(tl.uint64) + local.to(tl.uint64) * row_bytes
    col = tl.arange(0, DIM)
    if FP8:
        # A3 has no native FP8 conversion for this mapped-host path. Decode
        # E4M3FN bytes explicitly, including subnormals and NaN encodings.
        bits = tl.load(address.to(tl.pointer_type(tl.uint8)) + col).to(tl.int32) & 255
        exponent = (bits >> 3) & 15
        mantissa = bits & 7
        sign = (bits & 128) << 24
        normal = sign | ((exponent + 120) << 23) | (mantissa << 20)
        subnormal = (mantissa.to(tl.float32) * (2.0**-9)).to(
            tl.int32, bitcast=True
        ) | sign
        value = tl.where(exponent == 0, subnormal, normal).to(tl.float32, bitcast=True)
        value = tl.where((bits & 127) == 127, float("nan"), value)
    else:
        value = tl.load(address.to(tl.pointer_type(tl.int8)) + col).to(tl.float32)
    groups = tl.arange(0, DIM // GROUP)
    scale = (
        tl.load((address + DIM).to(tl.pointer_type(tl.uint8)) + groups).to(tl.int32)
        & 255
    )
    scale_bits = scale << 23
    scale_bits = tl.where(scale == 0, 0x00400000, scale_bits)
    scale_bits = tl.where(scale == 255, 0x7FC00000, scale_bits)
    scale = scale_bits.to(tl.float32, bitcast=True)
    value = tl.reshape(value, (DIM // GROUP, GROUP)) * scale[:, None]
    value = tl.reshape(value, (DIM,))
    tl.store(
        out + row.to(tl.int64) * DIM + col, tl.where(valid, value, 0).to(tl.bfloat16)
    )


def mapped_engram_gather(bases, ids, rows_per_owner, num_rows, dim, group, fp8):
    """FP32-decoded engram rows scaled by their E8M0 block scales.

    ``bases`` accepts two forms: an int64 tensor of per-owner base addresses
    on the ids device, or the uint8 table storage
    ``[num_owners, rows_per_owner, dim + dim // group]``. The other
    restrictions are validated before the launch.
    """
    if ids.ndim != 2:
        raise ValueError("ids must have shape [tokens, cols]")
    if ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("ids must use torch.int32 or torch.int64")
    if ids.device.type != "npu":
        raise ValueError("ids must be on an NPU")
    if dim <= 0 or dim & (dim - 1) != 0:
        raise ValueError("dim must be a positive power of two")
    if group <= 0 or dim % group != 0:
        raise ValueError("group must divide dim")
    if rows_per_owner <= 0:
        raise ValueError("rows_per_owner must be positive")
    if num_rows < 0:
        raise ValueError("num_rows must be nonnegative")
    entry_bytes = dim + dim // group
    owners = (num_rows + rows_per_owner - 1) // rows_per_owner
    if isinstance(bases, torch.Tensor) and bases.dtype == torch.uint8:
        if bases.ndim != 3:
            raise ValueError(
                "uint8 bases must have shape [num_owners, rows_per_owner, entry_bytes]"
            )
        if bases.shape[1] != rows_per_owner or bases.shape[2] != entry_bytes:
            raise ValueError("uint8 bases must match rows_per_owner and entry_bytes")
        if bases.shape[0] < owners:
            raise ValueError("uint8 bases must cover num_rows rows")
        if not bases.is_contiguous():
            raise ValueError("uint8 bases must be contiguous")
        if bases.device != ids.device:
            raise ValueError("bases must be on the same NPU as ids")
        bases = (
            torch.arange(owners, dtype=torch.int64, device=ids.device)
            * (rows_per_owner * entry_bytes)
            + bases.data_ptr()
        )
    if bases.ndim != 1:
        raise ValueError("bases must be one address per owner")
    if bases.dtype != torch.int64:
        raise ValueError("int64 base addresses are required")
    if bases.device != ids.device:
        raise ValueError("bases must be on the same NPU as ids")
    if bases.shape[0] < owners:
        raise ValueError("bases must cover num_rows rows")

    out = torch.empty((*ids.shape, dim), dtype=torch.bfloat16, device=ids.device)
    if ids.numel():
        _mapped_engram_kernel[(ids.numel(),)](
            bases,
            ids,
            out,
            ids.stride(0),
            ids.stride(1),
            ROWS_PER_OWNER=rows_per_owner,
            NUM_ROWS=num_rows,
            HEADS=ids.shape[1],
            DIM=dim,
            GROUP=group,
            FP8=fp8,
            num_warps=4,
        )
    return out
