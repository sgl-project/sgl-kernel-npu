# SPDX-License-Identifier: Apache-2.0

import torch

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator
from ..utils.tilelang_utils import tilelang_arch35_api_ready

_OP = "indexer.restore_mqa_indices"
_TILELANG_MAX_CANDIDATE_BLOCKS = 4096

_tilelang_fn = None
_triton_fn = None
_torch_native_fn = None


def _tilelang_supported(indices: torch.Tensor, blocks: torch.Tensor) -> bool:
    """TileLang vector loads require 32-byte (8-int32) row strides and C <= 4096."""
    return (
        indices.stride(0) % 8 == 0
        and blocks.stride(0) % 8 == 0
        and 0 < blocks.size(1) <= _TILELANG_MAX_CANDIDATE_BLOCKS
    )


@register_impl(_OP, "tilelang", supported_generations={Generation.ARCH35})
def _tilelang(indices, blocks, block_size):
    global _tilelang_fn
    if not tilelang_arch35_api_ready():
        raise RuntimeError(
            "restore_mqa_indices requires TileLang-Ascend with SimdVF on arch35"
        )
    if not _tilelang_supported(indices, blocks):
        raise ValueError(
            "TileLang restore_mqa_indices requires 8-element aligned row strides "
            f"and 0 < blocks.size(1) <= {_TILELANG_MAX_CANDIDATE_BLOCKS}"
        )
    if _tilelang_fn is None:
        from ...implementation.tilelang.indexer.restore_mqa_indices import (
            restore_mqa_indices,
        )

        _tilelang_fn = restore_mqa_indices
    return _tilelang_fn(indices, blocks, block_size)


@register_impl(_OP, "triton", supported_generations={Generation.ARCH35})
def _triton(*args):
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.indexer.restore_mqa_indices import (
            restore_mqa_indices,
        )

        _triton_fn = restore_mqa_indices
    return _triton_fn(*args)


@register_impl(_OP, "auto", supported_generations={Generation.ARCH35})
def _auto_arch35(indices, blocks, block_size):
    if tilelang_arch35_api_ready() and _tilelang_supported(indices, blocks):
        return _tilelang(indices, blocks, block_size)
    return _triton(indices, blocks, block_size)


@register_impl(_OP, "torch_native", supported_generations={Generation.ARCH35})
def _torch_native(*args):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.indexer.restore_mqa_indices import (
            restore_mqa_indices,
        )

        _torch_native_fn = restore_mqa_indices
    return _torch_native_fn(*args)


@register_operator(_OP)
def restore_mqa_indices(indices, blocks, block_size, *, impl="auto"):
    """Replace compact indices in place with logical token IDs, preserving -1."""
    if block_size not in (8, 16) or indices.ndim != 2 or blocks.ndim != 2:
        raise ValueError("expected two matrices and block_size 8 or 16")
    if (
        indices.device.type != "npu"
        or blocks.device != indices.device
        or indices.dtype != torch.int32
        or blocks.dtype != torch.int32
    ):
        raise ValueError("expected int32 indices and blocks on the same NPU")
    if (
        blocks.size(0) != indices.size(0)
        or not blocks.size(1)
        or not blocks.is_contiguous()
    ):
        raise ValueError("expected contiguous blocks[R,C] with C > 0")
    if indices.stride(1) != 1 or indices.stride(0) < indices.size(1):
        raise ValueError("index rows must be contiguous and nonoverlapping")
    return get_impl_by_name(_OP, impl)(indices, blocks, block_size)
