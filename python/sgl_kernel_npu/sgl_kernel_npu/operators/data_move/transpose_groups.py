# SPDX-License-Identifier: Apache-2.0

import torch

from ..utils.buffers import check_disjoint, check_input, check_row_width, check_tensor
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_triton_fn = None
_torch_native_fn = None


@register_impl("data_move.transpose_groups", "auto")
@register_impl("data_move.transpose_groups", "triton")
def _triton_impl(x, *, out):
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.data_move.transpose_groups import transpose_groups

        _triton_fn = transpose_groups
    return _triton_fn(x, out=out)


@register_impl("data_move.transpose_groups", "torch_native")
def _torch_native_impl(x, *, out):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.data_move.transpose_groups import (
            transpose_groups,
        )

        _torch_native_fn = transpose_groups
    return _torch_native_fn(x, out=out)


@register_operator("data_move.transpose_groups")
def transpose_groups(
    x: torch.Tensor, *, out: torch.Tensor, impl: str = "auto"
) -> torch.Tensor:
    """Swap the first two axes of BF16 [A,B,D] groups.

    Return the separate contiguous [B,A,D] output buffer. Each group's
    channels stay together. auto uses Triton.
    """
    check_input(x, ndim=3)
    first, second, width = x.shape
    check_row_width(width)
    check_tensor("out", out, (second, first, width), x.dtype, x.device)
    check_disjoint((out,), x)
    return get_impl_by_name("data_move.transpose_groups", impl)(x, out=out)
