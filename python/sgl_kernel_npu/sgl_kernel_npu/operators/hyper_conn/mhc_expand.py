"""Public mHC stream expansion operator with registered backends."""

import torch

from ..utils.generation import Generation, get_hardware
from ..utils.grad import detach_tensors
from ..utils.registry import get_impl_by_name, register_impl, register_operator
from ..utils.tile_kernels_utils import load_tile_kernels_mhc_op

_torch_native_fn = None


def _validate_inputs(x, hc_mult):
    if not isinstance(x, torch.Tensor):
        raise TypeError("x must be a torch.Tensor")
    if x.device.type != "npu":
        raise ValueError("x must be on an NPU")
    if x.ndim != 2:
        raise ValueError("x must have shape [T, C]")
    if x.dtype != torch.bfloat16:
        raise TypeError("x must be BF16")
    if not x.is_contiguous():
        raise ValueError("x must be contiguous")
    if x.shape[1] < 1 or x.shape[1] % 128 != 0:
        raise ValueError("C must be a positive multiple of 128")
    if isinstance(hc_mult, bool) or not isinstance(hc_mult, int) or hc_mult < 1:
        raise ValueError("hc_mult must be a positive integer")


def mhc_expand_available():
    """Whether the auto TileKernels backend is available on this process."""
    return (
        get_hardware().generation == Generation.ARCH35
        and load_tile_kernels_mhc_op("expand_to_mhc_fwd") is not None
    )


@register_impl(
    "hyper_conn.mhc_expand",
    "auto",
    supported_generations={Generation.ARCH35},
)
@register_impl(
    "hyper_conn.mhc_expand",
    "tile_kernels",
    supported_generations={Generation.ARCH35},
)
def _tile_kernels_mhc_expand(x, hc_mult):
    op = load_tile_kernels_mhc_op("expand_to_mhc_fwd")
    if op is None:
        raise RuntimeError(
            "mhc_expand auto requires tile_kernels.mhc.expand_to_mhc_fwd "
            "with TileLang-Ascend installed"
        )
    out = torch.empty((x.shape[0], hc_mult, x.shape[1]), dtype=x.dtype, device=x.device)
    op(x, out)
    return out


@register_impl("hyper_conn.mhc_expand", "torch_native")
def _torch_native_mhc_expand(x, hc_mult):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.hyper_conn.mhc_expand import mhc_expand

        _torch_native_fn = mhc_expand
    return _torch_native_fn(x, hc_mult)


@register_operator("hyper_conn.mhc_expand")
def mhc_expand(x, hc_mult=4, *, impl="auto"):
    """Expand [T, C] BF16 activations into ``hc_mult`` identical streams.

    ``auto`` selects TileKernels on ARCH35 when available; ``torch_native`` is
    an eager correctness reference. Returns a new [T, hc_mult, C] BF16 tensor.
    """
    (x,) = detach_tensors(x)
    _validate_inputs(x, hc_mult)
    if x.shape[0] == 0:
        return x.new_empty((0, hc_mult, x.shape[1]))
    return get_impl_by_name("hyper_conn.mhc_expand", impl)(x, hc_mult)
