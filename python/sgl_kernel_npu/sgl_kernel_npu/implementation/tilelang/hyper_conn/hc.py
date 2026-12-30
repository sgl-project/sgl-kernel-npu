"""TileLang-Ascend BF16 HC wrappers with general hardware-constraint validation."""

import math

import torch

from . import hc_core as core

_VL = 64
_MAX_TILELANG_HS = 8192
_MAX_INT32 = 2**31 - 1


def _tensors(values):
    if any(not isinstance(x, torch.Tensor) for x in values):
        raise ValueError("Expected tensors")
    device = values[0].device
    if device.type != "npu" or any(x.device != device for x in values):
        raise ValueError("Expected tensors on the same NPU")
    if any(x.dtype != torch.bfloat16 or not x.is_contiguous() for x in values):
        raise ValueError("Expected contiguous BF16 tensors")


def _dimensions(hc, hs):
    if (
        type(hc) is not int
        or type(hs) is not int
        or hc < 1
        or hs < _VL
        or hs > _MAX_TILELANG_HS
        or hs % _VL != 0
    ):
        raise ValueError(
            f"TileLang HC requires hc >= 1 and hs to be a multiple of {_VL} in [{_VL}, {_MAX_TILELANG_HS}], "
            f"got (hc={hc}, hs={hs})"
        )


def can_run_mix(x, down, up, hc, hs) -> bool:
    """Fast metadata-only check for TileLang HC mix."""
    if (
        type(hc) is not int
        or type(hs) is not int
        or hc < 1
        or hs < _VL
        or hs > _MAX_TILELANG_HS
        or hs % _VL != 0
    ):
        return False
    if any(not isinstance(t, torch.Tensor) for t in (x, down, up)):
        return False
    dev = x.device
    if dev.type != "npu" or down.device != dev or up.device != dev:
        return False
    if any(t.dtype != torch.bfloat16 or not t.is_contiguous() for t in (x, down, up)):
        return False
    width = hc * hs
    if x.ndim != 2 or down.ndim != 2 or up.ndim != 2:
        return False
    lowrank = down.shape[0]
    return (
        lowrank > 0
        and x.shape[1] == width
        and down.shape == (lowrank, width)
        and up.shape == (width, lowrank)
        and x.numel() <= _MAX_INT32
        and down.numel() <= _MAX_INT32
        and up.numel() <= _MAX_INT32
        and x.shape[0] * lowrank <= _MAX_INT32
    )


def can_run_combine(
    block, residual, normed, weight, hc, hs, norm_weight=None, norm_eps=1e-6
) -> bool:
    """Fast metadata-only check for TileLang HC combine / combine_and_norm."""
    if (
        type(hc) is not int
        or type(hs) is not int
        or hc < 1
        or hs < _VL
        or hs > _MAX_TILELANG_HS
        or hs % _VL != 0
    ):
        return False
    tensors = (block, residual, normed, weight)
    if norm_weight is not None:
        tensors = (*tensors, norm_weight)
    if any(not isinstance(t, torch.Tensor) for t in tensors):
        return False
    dev = block.device
    if dev.type != "npu" or any(t.device != dev for t in tensors):
        return False
    if any(t.dtype != torch.bfloat16 or not t.is_contiguous() for t in tensors):
        return False
    width = hc * hs
    if (
        residual.ndim != 2
        or residual.shape[1] != width
        or normed.shape != residual.shape
        or block.shape != (residual.shape[0], hs)
        or weight.shape != (hc, width)
    ):
        return False
    if residual.numel() > _MAX_INT32 or weight.numel() > _MAX_INT32:
        return False
    if norm_weight is not None:
        if norm_weight.shape != (width,):
            return False
        if (
            type(norm_eps) not in (int, float)
            or not math.isfinite(norm_eps)
            or norm_eps <= 0
        ):
            return False
    return True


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
    if (
        x.numel() > _MAX_INT32
        or down.numel() > _MAX_INT32
        or up.numel() > _MAX_INT32
        or x.shape[0] * lowrank > _MAX_INT32
    ):
        raise ValueError("TileLang HC mix input exceeds int32 indexing limit")
    if x.shape[0] == 0:
        return x.new_empty((0, hs))
    return core.mix(x, down, up, hc, hs)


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
    if residual.numel() > _MAX_INT32 or weight.numel() > _MAX_INT32:
        raise ValueError("TileLang HC combine input exceeds int32 indexing limit")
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
        return core.combine_and_norm(
            block, residual, normed, weight, norm_weight, norm_eps, hc, hs
        )
    if residual.shape[0] == 0:
        return torch.empty_like(residual)
    return core.combine(block, residual, normed, weight, hc, hs)
