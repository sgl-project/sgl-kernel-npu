"""General BF16 Triton HC wrappers: validate structural shapes and bound projection scratch.

Mix fuses the (1/hc)-scaled SiLU activation in Triton between BF16 projections.
Mix/combine use direct execution through 8192 rows and 4096-row chunks above it.
Weights are read live on every call, including during graph replay.
"""

import math

import torch

from . import hc_core as core


def _tensors(values):
    if any(not isinstance(x, torch.Tensor) for x in values):
        raise ValueError("Expected tensors")
    device = values[0].device
    if device.type != "npu" or any(x.device != device for x in values):
        raise ValueError("Expected tensors on the same NPU")
    if any(x.dtype != torch.bfloat16 or not x.is_contiguous() for x in values):
        raise ValueError("Expected contiguous BF16 tensors")


def _dimensions(hc, hs):
    if type(hc) is not int or type(hs) is not int or hc < 1 or hs < 1:
        raise ValueError(f"Expected positive integers (hc, hs), got ({hc}, {hs})")


def mix(x, down, up, hc, hs):
    _dimensions(hc, hs)
    _tensors((x, down, up))
    width = hc * hs
    lowrank = down.shape[0] if down.ndim == 2 else -1
    if (
        x.ndim != 2
        or x.shape[1] != width
        or lowrank <= 0
        or down.shape != (lowrank, width)
        or up.shape != (width, lowrank)
    ):
        raise ValueError(
            f"Expected x[R,{width}], down[L,{width}], up[{width},L] with positive L"
        )
    if x.shape[0] == 0:
        return x.new_empty((0, hs))
    implementation = core.mix if x.shape[0] <= core.DIRECT_ROWS else core.mix_chunked
    return implementation(x, down, up, hc, hs)


def combine(block, residual, normed, weight, hc, hs, norm_weight=None, norm_eps=1e-6):
    _dimensions(hc, hs)
    tensors = (block, residual, normed, weight)
    if norm_weight is not None:
        tensors = (*tensors, norm_weight)
    _tensors(tensors)
    width = hc * hs
    if (
        residual.ndim != 2
        or residual.shape[1] != width
        or normed.shape != residual.shape
        or block.shape != (residual.shape[0], hs)
        or weight.shape != (hc, width)
    ):
        raise ValueError(
            f"Expected block[R,{hs}], residual/normed[R,{width}], weight[{hc},{width}]"
        )
    if norm_weight is not None:
        if norm_weight.shape != (width,):
            raise ValueError(f"Expected norm_weight[{width}]")
        if (
            type(norm_eps) not in (int, float)
            or not math.isfinite(norm_eps)
            or norm_eps <= 0
        ):
            raise ValueError("Expected finite positive epsilon")
        if residual.shape[0] == 0:
            return torch.empty_like(residual), torch.empty_like(residual)
        implementation = (
            core.combine_and_norm
            if residual.shape[0] <= core.DIRECT_ROWS
            else core.combine_and_norm_chunked
        )
        return implementation(
            block, residual, normed, weight, norm_weight, norm_eps, hc, hs
        )
    if residual.shape[0] == 0:
        return torch.empty_like(residual)
    implementation = (
        core.combine if residual.shape[0] <= core.DIRECT_ROWS else core.combine_chunked
    )
    return implementation(block, residual, normed, weight, hc, hs)
