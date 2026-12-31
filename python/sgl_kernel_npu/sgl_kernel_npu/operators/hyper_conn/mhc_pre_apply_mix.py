"""Public mHC pre-mix collapse operator with registered backends."""

import torch

from ..utils.generation import Generation, get_hardware
from ..utils.grad import detach_tensors
from ..utils.registry import get_impl_by_name, register_impl, register_operator
from ..utils.tile_kernels_utils import load_tile_kernels_mhc_op

_torch_native_fn = None


def _validate_inputs(streams, mix):
    if not isinstance(streams, torch.Tensor) or not isinstance(mix, torch.Tensor):
        raise TypeError("streams and mix must be torch.Tensor inputs")
    device = streams.device
    if device.type != "npu" or mix.device != device:
        raise ValueError("streams and mix must be on the same NPU")
    if streams.ndim != 3:
        raise ValueError("streams must have shape [T, n, C]")
    rows, hc_mult, hidden = streams.shape
    if hc_mult < 1 or hidden < 1 or hidden % 128 != 0:
        raise ValueError("streams must have n >= 1 and C a positive multiple of 128")
    if mix.shape != (rows, hc_mult) or mix.dtype != torch.float32:
        raise TypeError("mix must be FP32 with shape [T, n]")
    if streams.dtype != torch.bfloat16:
        raise TypeError("streams must be BF16")
    if not streams.is_contiguous() or not mix.is_contiguous():
        raise ValueError("streams and mix must be contiguous")


def mhc_pre_apply_mix_available():
    """Whether the auto TileKernels backend is available on this process."""
    return (
        get_hardware().generation == Generation.ARCH35
        and load_tile_kernels_mhc_op("mhc_pre_apply_mix_fwd") is not None
    )


@register_impl(
    "hyper_conn.mhc_pre_apply_mix",
    "auto",
    supported_generations={Generation.ARCH35},
)
@register_impl(
    "hyper_conn.mhc_pre_apply_mix",
    "tile_kernels",
    supported_generations={Generation.ARCH35},
)
def _tile_kernels_mhc_pre_apply_mix(streams, mix):
    op = load_tile_kernels_mhc_op("mhc_pre_apply_mix_fwd")
    if op is None:
        raise RuntimeError(
            "mhc_pre_apply_mix auto requires tile_kernels.mhc.mhc_pre_apply_mix_fwd "
            "with TileLang-Ascend installed"
        )
    out = torch.empty(
        (streams.shape[0], streams.shape[2]), dtype=streams.dtype, device=streams.device
    )
    op(streams, mix, out)
    return out


@register_impl("hyper_conn.mhc_pre_apply_mix", "torch_native")
def _torch_native_mhc_pre_apply_mix(streams, mix):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.hyper_conn.mhc_pre_apply_mix import (
            mhc_pre_apply_mix,
        )

        _torch_native_fn = mhc_pre_apply_mix
    return _torch_native_fn(streams, mix)


@register_operator("hyper_conn.mhc_pre_apply_mix")
def mhc_pre_apply_mix(streams, mix, *, impl="auto"):
    """Collapse [T, n, C] BF16 residual streams with FP32 pre-mix weights.

    Computes ``out[t, c] = sum_j mix[t, j] * streams[t, j, c]`` in FP32 and
    returns a new [T, C] BF16 tensor. ``auto`` selects TileKernels on ARCH35
    when available; ``torch_native`` is an eager correctness reference.
    """
    streams, mix = detach_tensors(streams, mix)
    _validate_inputs(streams, mix)
    if streams.shape[0] == 0:
        return streams.new_empty((0, streams.shape[2]))
    return get_impl_by_name("hyper_conn.mhc_pre_apply_mix", impl)(streams, mix)
