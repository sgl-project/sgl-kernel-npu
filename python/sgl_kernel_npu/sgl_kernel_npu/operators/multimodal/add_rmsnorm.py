# SPDX-License-Identifier: Apache-2.0

import torch

from ..utils.buffers import check_disjoint, check_input, check_row_width, check_tensor
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_triton_fn = None
_torch_native_fn = None
_FP32 = torch.finfo(torch.float32)


@register_impl("multimodal.add_rmsnorm", "auto")
@register_impl("multimodal.add_rmsnorm", "triton")
def _triton_impl(x, branch, weight, eps, *, out):
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.multimodal.add_rmsnorm import add_rmsnorm

        _triton_fn = add_rmsnorm
    return _triton_fn(x, branch, weight, eps, out=out)


@register_impl("multimodal.add_rmsnorm", "torch_native")
def _torch_native_impl(x, branch, weight, eps, *, out):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.multimodal.add_rmsnorm import add_rmsnorm

        _torch_native_fn = add_rmsnorm
    return _torch_native_fn(x, branch, weight, eps, out=out)


@register_operator("multimodal.add_rmsnorm")
def add_rmsnorm(
    x: torch.Tensor,
    branch: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    out: tuple[torch.Tensor, torch.Tensor],
    impl: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Add BF16 [T,D] rows and normalize the rounded sum in FP32.

    Use FP32 [D] weights and a positive normal FP32 eps. Return out as
    two BF16 [T,D] buffers (residual, normalized). Only the residual may
    reuse x, and only exactly. auto uses Triton.
    """
    check_input(x)
    width = x.shape[1]
    check_row_width(width)
    if not isinstance(eps, float) or not _FP32.tiny <= eps <= _FP32.max:
        raise ValueError("eps must be a positive, normal FP32 float")
    check_tensor("weight", weight, (width,), torch.float32, x.device)
    residual, normalized = out
    check_tensor("branch", branch, x.shape, x.dtype, x.device)
    check_tensor("residual", residual, x.shape, x.dtype, x.device)
    check_tensor("normalized", normalized, x.shape, x.dtype, x.device)
    check_disjoint(out, x, branch, weight, allow_inplace=True)
    return get_impl_by_name("multimodal.add_rmsnorm", impl)(
        x, branch, weight, eps, out=out
    )
