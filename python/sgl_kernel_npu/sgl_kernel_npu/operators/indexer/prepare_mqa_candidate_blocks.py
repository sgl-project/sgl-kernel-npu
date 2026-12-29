# SPDX-License-Identifier: Apache-2.0

import torch

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_OP = "indexer.prepare_mqa_candidate_blocks"

_triton_fn = None
_torch_native_fn = None


@register_impl(_OP, "auto", supported_generations={Generation.ARCH35})
@register_impl(_OP, "triton", supported_generations={Generation.ARCH35})
def _triton(*args):
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.indexer.prepare_mqa_candidate_blocks import (
            prepare_mqa_candidate_blocks,
        )

        _triton_fn = prepare_mqa_candidate_blocks
    return _triton_fn(*args)


@register_impl(_OP, "torch_native", supported_generations={Generation.ARCH35})
def _torch_native(*args):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.indexer.prepare_mqa_candidate_blocks import (
            prepare_mqa_candidate_blocks,
        )

        _torch_native_fn = prepare_mqa_candidate_blocks
    return _torch_native_fn(*args)


@register_operator(_OP)
def prepare_mqa_candidate_blocks(
    candidates, counts, lengths, block_size, *, impl="auto"
):
    """Pad sorted logical blocks with INT_MAX and count visible compact tokens.

    Valid candidates are the first counts[i] entries in row i, sorted by ID.
    Only the final visible block can be partial.
    """
    if block_size not in (8, 16) or candidates.ndim != 2 or candidates.size(1) == 0:
        raise ValueError("expected candidates[R,C], C > 0 and block_size 8 or 16")
    if candidates.device.type != "npu" or candidates.dtype != torch.int32:
        raise ValueError("expected int32 candidates on NPU")
    for x in (counts, lengths):
        if (
            x.device != candidates.device
            or x.dtype != torch.int32
            or x.shape != (candidates.size(0),)
        ):
            raise ValueError(
                "expected int32 counts and lengths of shape [R] on the same NPU"
            )
    if not lengths.is_contiguous():
        raise ValueError("lengths must be contiguous")
    return get_impl_by_name(_OP, impl)(candidates, counts, lengths, block_size)
