"""Shared table lookup for compressed KV and Index-K on Ascend 950."""

import torch

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_OP = "indexer.compressed_index_rope"

_triton_fn = None
_torch_native_fn = None


@register_impl(_OP, "auto", supported_generations={Generation.ARCH35})
@register_impl(_OP, "triton", supported_generations={Generation.ARCH35})
def _triton(*args):
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.indexer.compressed_index_rope import (
            compressed_index_rope,
        )

        _triton_fn = compressed_index_rope
    return _triton_fn(*args)


@register_impl(_OP, "torch_native", supported_generations={Generation.ARCH35})
def _torch_native(*args):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.indexer.compressed_index_rope import (
            compressed_index_rope,
        )

        _torch_native_fn = compressed_index_rope
    return _torch_native_fn(*args)


@register_operator(_OP)
def compressed_index_rope(
    latent, positions, slots, cos_table, sin_table, *, impl="auto"
):
    """Rotate the last 64 BF16 channels and prepare Index-K inputs without mutation.

    All inputs are contiguous and on the same NPU. Positions and slots are
    signed int32 or int64 vectors. Invalid positions select row 0 and set the
    returned slot to -1. A padding slot alone does not change the position.

    Returns BF16 KV [T,D], FP32 cosine and sine rows [T,64] and int64 slots [T].
    The default implementation is Triton on arch35.
    """
    if (
        latent.device.type != "npu"
        or latent.dtype != torch.bfloat16
        or latent.ndim != 2
        or not 64 <= latent.size(1) <= 1024
    ):
        raise ValueError("latent must be BF16 [T,D] on NPU with 64 <= D <= 1024")
    for x in (latent, positions, slots, cos_table, sin_table):
        if x.device != latent.device or not x.is_contiguous():
            raise ValueError("all inputs must be contiguous on the same NPU")
    for x in (positions, slots):
        if x.dtype not in (torch.int32, torch.int64) or x.shape != (latent.size(0),):
            raise ValueError("positions and slots must be int32 or int64 [T]")
    if (
        cos_table.dtype != torch.float32
        or sin_table.dtype != torch.float32
        or cos_table.ndim != 2
        or cos_table.size(0) == 0
        or cos_table.size(1) != 64
        or sin_table.shape != cos_table.shape
    ):
        raise ValueError(
            "cos_table and sin_table must be matching FP32 [P,64] with P > 0"
        )
    return get_impl_by_name(_OP, impl)(latent, positions, slots, cos_table, sin_table)
