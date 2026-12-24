# SPDX-License-Identifier: Apache-2.0
"""Eager tensor references with explicit rounding boundaries."""

import torch
import torch.nn.functional as F


def split_qkv_rope(projection, cos, sin, *, out):
    tokens, heads, dim = out[0].shape
    parts = projection.view(tokens, len(out), heads, dim).unbind(1)
    c = cos[:, None, : dim // 2]
    s = sin[:, None, : dim // 2]
    for part, dest in zip(parts[:-1], out[:-1]):
        left, right = part.float().chunk(2, dim=-1)
        rotated = torch.cat((left * c - right * s, right * c + left * s), dim=-1)
        dest.copy_(rotated)
    out[-1].copy_(parts[-1])
    return out


def packed_silu_mul(x, *, out=None):
    gate, up = x.chunk(2, dim=-1)
    return torch.mul(F.silu(gate), up, out=out)


def add_residual_square(x, branch, *, out):
    residual, squares = out
    torch.add(x, branch, out=residual)
    torch.square(residual.float(), out=squares)
    return out


def rmsnorm_from_mean_square(x, mean_square, weight, eps, *, out):
    scaled = x.float() * torch.rsqrt(mean_square + eps)
    out.copy_(scaled * weight)
    return out


def add_rmsnorm(x, branch, weight, eps, *, out):
    residual, normalized = out
    torch.add(x, branch, out=residual)
    means = residual.float().square().mean(-1, keepdim=True)
    rmsnorm_from_mean_square(residual, means, weight, eps, out=normalized)
    return out


def transpose_vision_groups(x, *, out):
    return out.copy_(x.transpose(0, 1))


def resample_rows_u8(x, indices, weights, *, precision_bits):
    acc = x.new_full(
        (indices.shape[1], x.shape[1]), 1 << (precision_bits - 1), dtype=torch.int32
    )
    for index, weight in zip(indices.clamp(0, x.shape[0] - 1), weights):
        acc.addcmul_(x.index_select(0, index), weight[:, None])
    return (acc >> precision_bits).clamp_(0, 255).to(torch.uint8)
