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


def mix(x, down, up, hc, hs, return_extra_rows: int = 0):
    _dimensions(hc, hs)
    _tensors((x, down, up))
    if type(return_extra_rows) is not int or return_extra_rows < 0:
        raise ValueError(
            f"Expected non-negative int return_extra_rows, got {return_extra_rows}"
        )
    width = hc * hs
    lowrank = up.shape[1] if up.ndim == 2 else -1
    if (
        x.ndim != 2
        or x.shape[1] != width
        or down.ndim != 2
        or up.ndim != 2
        or lowrank <= 0
        or down.shape[1] != width
        or up.shape != (width, lowrank)
        or (
            down.shape[0] != lowrank
            if return_extra_rows == 0
            else down.shape[0] < lowrank + return_extra_rows
        )
    ):
        raise ValueError(
            f"Expected x[R,{width}], down[>=L+extra,{width}], up[{width},L] with positive L"
        )
    if x.shape[0] == 0:
        y = x.new_empty((0, hs))
        if return_extra_rows > 0:
            return y, x.new_empty((0, return_extra_rows))
        return y
    implementation = core.mix if x.shape[0] <= core.DIRECT_ROWS else core.mix_chunked
    return implementation(x, down, up, hc, hs, return_extra_rows=return_extra_rows)


def combine(
    block,
    residual,
    normed,
    weight,
    hc,
    hs,
    norm_weight=None,
    norm_eps=1e-6,
    precomputed_gates=None,
):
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
    if precomputed_gates is not None:
        if (
            not isinstance(precomputed_gates, torch.Tensor)
            or precomputed_gates.device != residual.device
            or precomputed_gates.dtype not in (torch.bfloat16, torch.float32)
            or precomputed_gates.ndim != 2
            or precomputed_gates.shape != (residual.shape[0], hc)
            or precomputed_gates.stride(1) != 1
        ):
            raise ValueError(
                f"Expected precomputed_gates[R,{hc}] contiguous in dim 1 (bf16/fp32)"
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
            block,
            residual,
            normed,
            weight,
            norm_weight,
            norm_eps,
            hc,
            hs,
            precomputed_gates=precomputed_gates,
        )
    if residual.shape[0] == 0:
        return torch.empty_like(residual)
    implementation = (
        core.combine if residual.shape[0] <= core.DIRECT_ROWS else core.combine_chunked
    )
    return implementation(
        block, residual, normed, weight, hc, hs, precomputed_gates=precomputed_gates
    )
