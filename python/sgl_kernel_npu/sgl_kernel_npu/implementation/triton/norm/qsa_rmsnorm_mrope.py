# SPDX-License-Identifier: Apache-2.0
"""Adapted from the vLLM NPU plugin, linearnorm/qsa_rmsnorm_mrope.py."""

import torch
import triton
import triton.language as tl


@triton.jit
def _saturate_e4m3(x):
    # Materialize BF16 rounding before widening. A direct cast can fold into
    # RoPE arithmetic on A5 and change E4M3 tie-breaking by one ULP.
    bits = x.to(tl.int16, bitcast=True).to(tl.int32)
    value = (bits << 16).to(tl.float32, bitcast=True)
    # On arch35 the Triton E4M3 conversion saturates finite overflow at +/-448.
    return value.to(tl.float8e4nv)


@triton.jit
def _qsa_rmsnorm_mrope_kernel(
    input_ptr,
    weight_ptr,
    cos_sin_ptr,
    positions_ptr,
    output_ptr,
    slots_ptr,
    output_rows_count,
    input_stride_token,
    input_stride_head,
    cos_sin_stride_axis,
    cos_sin_stride_token,
    output_stride_token,
    output_stride_head,
    position_stride_axis,
    position_stride_token,
    cache_rows: tl.constexpr,
    lookup_positions: tl.constexpr,
    head_dim: tl.constexpr,
    eps: tl.constexpr,
    mrope_section_h: tl.constexpr,
    mrope_section_w: tl.constexpr,
    rope_dim: tl.constexpr,
    has_mrope: tl.constexpr,
    block_dim: tl.constexpr,
    fp8_output: tl.constexpr,
    store_keys: tl.constexpr,
):
    token_id = tl.program_id(0)
    if store_keys:
        # One program owns one E4M3 key. Check its slot before any row access
        # so each store only needs the static feature bounds. Slot zero is valid.
        slot = tl.load(slots_ptr + token_id).to(tl.int64)
        if (slot < 0) | (slot >= output_rows_count):
            return
    head_id = tl.program_id(1)
    offsets = tl.arange(0, block_dim)
    mask = offsets < head_dim
    input_row = input_ptr + token_id * input_stride_token + head_id * input_stride_head
    values = tl.load(input_row + offsets, mask=mask, other=0.0).to(tl.float32)
    weight = tl.load(weight_ptr + offsets, mask=mask, other=0.0).to(tl.float32) + 1.0
    variance = tl.sum(values * values, axis=0) / head_dim
    reciprocal_std = tl.rsqrt(variance + eps)
    normalized = (values * reciprocal_std * weight).to(tl.bfloat16)

    half_rope_dim: tl.constexpr = rope_dim // 2
    rotary_offsets = tl.arange(0, half_rope_dim)
    if has_mrope:
        h_mask = (rotary_offsets % 3 == 1) & (rotary_offsets < mrope_section_h * 3)
        w_mask = (rotary_offsets % 3 == 2) & (rotary_offsets < mrope_section_w * 3)
        if lookup_positions:
            pos = positions_ptr + token_id * position_stride_token
            t = tl.load(pos)
            h = tl.load(pos + position_stride_axis)
            w = tl.load(pos + 2 * position_stride_axis)
            # The 2-D ATen lookup accepts negative positions.
            t = tl.where(t < 0, t + cache_rows, t)
            h = tl.where(h < 0, h + cache_rows, h)
            w = tl.where(w < 0, w + cache_rows, w)
            ok_t = (t >= 0) & (t < cache_rows)
            ok_h = (h >= 0) & (h < cache_rows)
            ok_w = (w >= 0) & (w < cache_rows)
            tl.device_assert(ok_t & ok_h & ok_w, "QSA MRoPE position out of range")
            t_row = cos_sin_ptr + t * cos_sin_stride_token + rotary_offsets
            h_row = cos_sin_ptr + h * cos_sin_stride_token + rotary_offsets
            w_row = cos_sin_ptr + w * cos_sin_stride_token + rotary_offsets
            cos_t = tl.load(t_row, mask=ok_t, other=0.0).to(tl.bfloat16).to(tl.float32)
            cos_h = tl.load(h_row, mask=ok_h, other=0.0).to(tl.bfloat16).to(tl.float32)
            cos_w = tl.load(w_row, mask=ok_w, other=0.0).to(tl.bfloat16).to(tl.float32)
            sin_t = (
                tl.load(t_row + half_rope_dim, mask=ok_t, other=0.0)
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            sin_h = (
                tl.load(h_row + half_rope_dim, mask=ok_h, other=0.0)
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            sin_w = (
                tl.load(w_row + half_rope_dim, mask=ok_w, other=0.0)
                .to(tl.bfloat16)
                .to(tl.float32)
            )
        else:
            cache_row = cos_sin_ptr + token_id * cos_sin_stride_token
            cos_t = tl.load(cache_row + rotary_offsets).to(tl.float32)
            cos_h = tl.load(cache_row + cos_sin_stride_axis + rotary_offsets).to(
                tl.float32
            )
            cos_w = tl.load(cache_row + 2 * cos_sin_stride_axis + rotary_offsets).to(
                tl.float32
            )
            sin_t = tl.load(cache_row + rotary_offsets + half_rope_dim).to(tl.float32)
            sin_h = tl.load(
                cache_row + cos_sin_stride_axis + rotary_offsets + half_rope_dim
            ).to(tl.float32)
            sin_w = tl.load(
                cache_row + 2 * cos_sin_stride_axis + rotary_offsets + half_rope_dim
            ).to(tl.float32)
        cos = tl.where(h_mask, cos_h, tl.where(w_mask, cos_w, cos_t))
        sin = tl.where(h_mask, sin_h, tl.where(w_mask, sin_w, sin_t))
    else:
        cache_row = cos_sin_ptr + token_id * cos_sin_stride_token
        cos = tl.load(cache_row + rotary_offsets).to(tl.float32)
        sin = tl.load(cache_row + rotary_offsets + half_rope_dim).to(tl.float32)
    first = tl.load(input_row + rotary_offsets).to(tl.float32)
    first_weight = tl.load(weight_ptr + rotary_offsets).to(tl.float32) + 1.0
    first = (first * reciprocal_std * first_weight).to(tl.bfloat16)
    second_offsets = rotary_offsets + half_rope_dim
    second = tl.load(input_row + second_offsets).to(tl.float32)
    second_weight = tl.load(weight_ptr + second_offsets).to(tl.float32) + 1.0
    second = (second * reciprocal_std * second_weight).to(tl.bfloat16)
    first_cos = (first * cos).to(tl.bfloat16)
    second_sin = (second * sin).to(tl.bfloat16)
    second_cos = (second * cos).to(tl.bfloat16)
    first_sin = (first * sin).to(tl.bfloat16)
    rotated_first = (first_cos - second_sin).to(tl.bfloat16)
    rotated_second = (second_cos + first_sin).to(tl.bfloat16)

    if store_keys:
        output_row = output_ptr + slot * head_dim
    else:
        output_row = (
            output_ptr + token_id * output_stride_token + head_id * output_stride_head
        )
    if fp8_output:
        # Preserve BF16 rounding through the rotation, then saturate once on store.
        if rope_dim < head_dim:
            tl.store(
                output_row + offsets,
                _saturate_e4m3(normalized),
                mask=mask & (offsets >= rope_dim),
            )
        tl.store(output_row + rotary_offsets, _saturate_e4m3(rotated_first))
        tl.store(
            output_row + rotary_offsets + half_rope_dim,
            _saturate_e4m3(rotated_second),
        )
    else:
        tl.store(output_row + offsets, normalized, mask=mask)
        tl.store(output_row + rotary_offsets, rotated_first)
        tl.store(output_row + rotary_offsets + half_rope_dim, rotated_second)


def qsa_rmsnorm_mrope(
    tensor: torch.Tensor,
    weight: torch.Tensor,
    cos_sin: torch.Tensor,
    eps: float,
    mrope_section: list[int],
    rope_dim: int,
    positions=None,
    *,
    output_dtype=None,
    cache=None,
    cache_slots=None,
) -> torch.Tensor:
    if (
        tensor.stride(-1) != 1
        or weight.ndim != 1
        or weight.shape[0] != tensor.shape[-1]
    ):
        raise ValueError(
            "QSA norm+RoPE requires contiguous head rows and matching weight"
        )
    if cos_sin.ndim not in (2, 3) or cos_sin.shape[-1] != rope_dim:
        raise ValueError("QSA norm+RoPE received an invalid rotary cache view")
    if positions is None and cos_sin.shape[-2] != tensor.shape[0]:
        raise ValueError("QSA norm+RoPE token and rotary rows must match")

    if weight.stride(0) != 1 or cos_sin.stride(-1) != 1:
        raise ValueError("weight and rotary values must have unit last stride")
    if cos_sin.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("rotary values must be BF16 or FP32")
    if tensor.device != weight.device or tensor.device != cos_sin.device:
        raise ValueError("input, weight and rotary values must share a device")
    if positions is not None and (
        positions.device != tensor.device
        or positions.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("positions must be integer indices on the input device")
    has_mrope = positions is not None or cos_sin.ndim == 3
    if has_mrope and len(mrope_section) != 3:
        raise ValueError("MRoPE requires three sections")
    if positions is not None:
        if (
            positions.shape != (3, tensor.shape[0])
            or cos_sin.ndim != 2
            or cos_sin.stride(-1) != 1
        ):
            raise ValueError("invalid raw MRoPE lookup")
        cos_sin_stride_axis = 0
    elif has_mrope:
        if cos_sin.shape[0] != 3 or len(mrope_section) != 3:
            raise ValueError("QSA MRoPE requires three position axes and sections")
        cos_sin_stride_axis = cos_sin.stride(0)
    else:
        cos_sin_stride_axis = 0

    num_tokens, num_heads, head_dim = tensor.shape
    output = (
        cache if cache is not None else torch.empty_like(tensor, dtype=output_dtype)
    )
    if not num_tokens:
        return output
    _qsa_rmsnorm_mrope_kernel[(num_tokens, num_heads)](
        tensor,
        weight,
        cos_sin,
        positions if positions is not None else cos_sin,
        output,
        cache_slots if cache is not None else tensor,
        output.shape[0],
        tensor.stride(0),
        tensor.stride(1),
        cos_sin_stride_axis,
        cos_sin.stride(-2),
        output.stride(0),
        output.stride(1),
        position_stride_axis=positions.stride(0) if positions is not None else 0,
        position_stride_token=positions.stride(1) if positions is not None else 0,
        cache_rows=cos_sin.shape[0] if positions is not None else 0,
        lookup_positions=positions is not None,
        head_dim=head_dim,
        eps=eps,
        mrope_section_h=mrope_section[1] if has_mrope else 0,
        mrope_section_w=mrope_section[2] if has_mrope else 0,
        rope_dim=rope_dim,
        has_mrope=has_mrope,
        block_dim=triton.next_power_of_2(head_dim),
        fp8_output=output_dtype == torch.float8_e4m3fn,
        store_keys=cache is not None,
        num_warps=1,
        num_stages=1,
    )
    return output
