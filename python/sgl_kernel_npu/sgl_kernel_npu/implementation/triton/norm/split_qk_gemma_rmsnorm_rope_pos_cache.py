"""Fused normalization and indexed rotary embedding for packed index Q/K."""

import torch
import torch_npu
import triton
import triton.language as tl
import triton.language.extra.cann.extension as al

from ..utils.triton_utils import get_device_properties

# MiniMax M3.1 TP8 emits one 128D index Q followed by one 128D index K;
# its NeoX rotary prefix is 64D and the cache packs 32 cosine plus 32 sine values.
_HEAD_DIM = 128
# Two rows per tile is the production-validated layout for the M3.1 TP8
# target-verify shapes. Keeping it internal avoids exposing a tuning knob.
_TILE_ROWS = 2


@triton.jit
def _rotate_head(values, cos, sin, tile_rows: tl.constexpr):
    first = al.extract_slice(
        values,
        offsets=(0, 0),
        sizes=(tile_rows, 32),
        strides=(1, 1),
    ).to(tl.float32)
    second = al.extract_slice(
        values,
        offsets=(0, 32),
        sizes=(tile_rows, 32),
        strides=(1, 1),
    ).to(tl.float32)
    rotated_first = (first * cos - second * sin).to(tl.bfloat16)
    rotated_second = (second * cos + first * sin).to(tl.bfloat16)
    result = al.insert_slice(
        values,
        rotated_first,
        offsets=(0, 0),
        sizes=(tile_rows, 32),
        strides=(1, 1),
    )
    return al.insert_slice(
        result,
        rotated_second,
        offsets=(0, 32),
        sizes=(tile_rows, 32),
        strides=(1, 1),
    )


@triton.jit
def _split_qk_gemma_rmsnorm_rope_pos_cache_kernel(
    packed_qk,
    normalized_qk,
    reciprocal_rms,
    k_weight,
    positions,
    cos_sin_cache,
    q_output,
    k_output,
    rows,
    cache_rows: tl.constexpr,
    tile_rows: tl.constexpr,
):
    # These fixed widths are the public operator contract documented above.
    feature_offsets = tl.arange(0, 128)
    cache_offsets = tl.arange(0, 32)
    k_scale = tl.load(k_weight + feature_offsets).to(tl.float32)

    for tile in tl.range(tl.program_id(0), rows // tile_rows, tl.num_programs(0)):
        row_offsets = tile * tile_rows + tl.arange(0, tile_rows)
        packed_offsets = row_offsets[:, None] * 256 + feature_offsets[None, :]
        output_offsets = row_offsets[:, None] * 128 + feature_offsets[None, :]

        inv = tl.load(
            reciprocal_rms + tile * (tile_rows * 2) + tl.arange(0, tile_rows * 2)
        ).reshape(tile_rows, 2)
        k_inv = al.extract_slice(
            inv, offsets=(0, 1), sizes=(tile_rows, 1), strides=(1, 1)
        )
        k_values = tl.load(packed_qk + packed_offsets + 128).to(tl.float32)
        k_values = (k_values * k_inv * k_scale[None, :]).to(tl.bfloat16)

        # npu_rms_norm already produces Q with the required BF16 cast boundary.
        q_values = tl.load(normalized_qk + packed_offsets)
        cos = tl.zeros((tile_rows, 32), dtype=tl.float32)
        sin = tl.zeros((tile_rows, 32), dtype=tl.float32)
        for tile_row in tl.static_range(tile_rows):
            position = tl.load(positions + tile * tile_rows + tile_row).to(tl.int32)
            position = tl.minimum(tl.maximum(position, 0), cache_rows - 1)
            cache_base = position * 64 + cache_offsets
            row_cos = tl.load(cos_sin_cache + cache_base).to(tl.float32).reshape(1, 32)
            row_sin = (
                tl.load(cos_sin_cache + cache_base + 32).to(tl.float32).reshape(1, 32)
            )
            cos = al.insert_slice(
                cos,
                row_cos,
                offsets=(tile_row, 0),
                sizes=(1, 32),
                strides=(1, 1),
            )
            sin = al.insert_slice(
                sin,
                row_sin,
                offsets=(tile_row, 0),
                sizes=(1, 32),
                strides=(1, 1),
            )

        q_values = _rotate_head(q_values, cos, sin, tile_rows)
        k_values = _rotate_head(k_values, cos, sin, tile_rows)
        tl.store(q_output + output_offsets, q_values)
        tl.store(k_output + output_offsets, k_values)


def split_qk_gemma_rmsnorm_rope_pos_cache(
    input_tensor: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
):
    """Normalize packed index Q/K and apply NeoX RoPE from a packed cache."""
    rows = input_tensor.shape[0]
    # One CANN call preserves the production RMSNorm reduction and BF16 rounding.
    normalized_qk, reciprocal_rms = torch_npu.npu_rms_norm(
        input_tensor.view(-1, _HEAD_DIM), q_weight, eps
    )
    q_output = torch.empty(
        (rows, _HEAD_DIM), dtype=input_tensor.dtype, device=input_tensor.device
    )
    k_output = torch.empty_like(q_output)
    _, vector_cores = get_device_properties()
    grid = (min(rows // _TILE_ROWS, vector_cores),)
    _split_qk_gemma_rmsnorm_rope_pos_cache_kernel[grid](
        input_tensor,
        normalized_qk,
        reciprocal_rms,
        k_weight,
        positions,
        cos_sin_cache,
        q_output,
        k_output,
        rows,
        cache_rows=cos_sin_cache.shape[0],
        tile_rows=_TILE_ROWS,
    )
    return q_output, k_output
