"""Block scores for causal candidate selection."""

import torch

from ..utils.generation import Generation, get_hardware
from ..utils.registry import get_impl_by_name, register_impl, register_operator
from ..utils.tilelang_utils import tilelang_available


@register_impl("indexer.candidate_block_max", "torch_native")
def _torch_native(logits, lengths, block_size):
    from ...implementation.torch_native.indexer.candidate_block_max import (
        candidate_block_max,
    )

    return candidate_block_max(logits, lengths, block_size)


@register_impl(
    "indexer.candidate_block_max", "tilelang", supported_generations={Generation.ARCH35}
)
def _tilelang(logits, lengths, block_size):
    if not tilelang_available():
        raise RuntimeError("candidate_block_max requires TileLang-Ascend on arch35")
    from ...implementation.tilelang.indexer.candidate_block_max import (
        candidate_block_max,
    )

    return candidate_block_max(logits, lengths, block_size)


@register_impl("indexer.candidate_block_max", "auto")
def _auto(logits, lengths, block_size):
    if get_hardware().generation is Generation.ARCH35 and tilelang_available():
        return _tilelang(logits, lengths, block_size)
    return _torch_native(logits, lengths, block_size)


@register_operator("indexer.candidate_block_max")
def candidate_block_max(logits, lengths, block_size, *, impl="auto"):
    """Reduce BF16 logits [R, W] over blocks of 8 or 16 visible tokens.

    lengths is contiguous int32 [R] on the same NPU with values in [0, W].
    Return BF16 scores with 1024-byte row alignment and int32 block counts.
    Only scores[r, :counts[r]] are defined. The last visible block gets +inf.
    """
    if not isinstance(block_size, int) or block_size not in (8, 16):
        raise ValueError("block_size must be 8 or 16")
    if (
        logits.device.type != "npu"
        or logits.dtype != torch.bfloat16
        or logits.ndim != 2
        or logits.stride(1) != 1
        or logits.stride(0) < logits.size(1)
    ):
        raise ValueError("logits must be BF16 [R, W] on NPU with contiguous columns")
    if (
        lengths.device != logits.device
        or lengths.dtype != torch.int32
        or lengths.shape != (logits.size(0),)
        or not lengths.is_contiguous()
    ):
        raise ValueError("lengths must be contiguous int32 [R] on logits.device")
    return get_impl_by_name("indexer.candidate_block_max", impl)(
        logits, lengths, block_size
    )
