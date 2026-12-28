# SPDX-License-Identifier: MIT
# Source: TileKernels/tile_kernels/torch/rope.py (MIT).
"""Pure-PyTorch rotary embedding reference for fused KV transforms."""

import torch


def apply_rotary_ref(
    x: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    *,
    interleaved: bool = True,
    conjugate: bool = False,
    round_coefficients: bool = False,
) -> torch.Tensor:
    """Apply rotary embedding in place to ``x[..., :rotary_dim]``.

    ``cos_sin_cache`` is ``[max_position, rotary_dim]`` fp32 with cos in the
    first half and sin in the second half. ``positions`` indexes its rows.
    """
    rotary_dim = cos_sin_cache.shape[-1]
    half = rotary_dim // 2
    cos = cos_sin_cache[:, :half]
    sin = cos_sin_cache[:, half:]
    if round_coefficients:
        cos = cos.to(torch.bfloat16).to(torch.float32)
        sin = sin.to(torch.bfloat16).to(torch.float32)
    row_index = positions.long()
    cos_full = cos[row_index].unsqueeze(-2)
    sin_full = sin[row_index].unsqueeze(-2)
    if conjugate:
        sin_full = -sin_full

    x_rotary = x[..., :rotary_dim]
    original = x_rotary.clone()
    if interleaved:
        first = original[..., 0::2]
        second = original[..., 1::2]
    else:
        first = original[..., :half]
        second = original[..., half:]

    first_result = first * cos_full - second * sin_full
    second_result = first * sin_full + second * cos_full
    if interleaved:
        x_rotary[..., 0::2] = first_result
        x_rotary[..., 1::2] = second_result
    else:
        x_rotary[..., :half] = first_result
        x_rotary[..., half:] = second_result
    return x


__all__ = ["apply_rotary_ref"]
