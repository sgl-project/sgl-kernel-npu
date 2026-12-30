# SPDX-License-Identifier: Apache-2.0

import torch

from ..utils.buffers import INDEX_LIMIT, check_input, check_tensor
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_triton_fn = None
_torch_native_fn = None


@register_impl("multimodal.resample_rows_u8", "auto")
@register_impl("multimodal.resample_rows_u8", "triton")
def _triton_impl(x, indices, weights, *, precision_bits):
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.multimodal.resample_rows_u8 import (
            resample_rows_u8,
        )

        _triton_fn = resample_rows_u8
    return _triton_fn(x, indices, weights, precision_bits=precision_bits)


@register_impl("multimodal.resample_rows_u8", "torch_native")
def _torch_native_impl(x, indices, weights, *, precision_bits):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.multimodal.resample_rows_u8 import (
            resample_rows_u8,
        )

        _torch_native_fn = resample_rows_u8
    return _torch_native_fn(x, indices, weights, precision_bits=precision_bits)


@register_operator("multimodal.resample_rows_u8")
def resample_rows_u8(
    x: torch.Tensor,
    indices: torch.Tensor,
    weights: torch.Tensor,
    *,
    precision_bits: int,
    impl: str = "auto",
) -> torch.Tensor:
    """Filter uint8 [H,W] rows into a uint8 [R,W] tensor.

    Indices and signed weights are int32 [K,R] tables with K taps.
    Clamp source rows to the input extent. Use 1 to 31 fractional bits
    and keep products and partial sums including the rounding bias
    within int32. auto uses Triton.
    """
    check_input(x, dtype=torch.uint8)
    if indices.ndim != 2:
        raise ValueError("expected a matrix of row indices")
    check_tensor("indices", indices, indices.shape, torch.int32, x.device)
    check_tensor("weights", weights, indices.shape, torch.int32, x.device)
    sizes = (indices.numel(), indices.shape[1] * x.shape[1])
    if min(sizes) == 0 or max(sizes) >= INDEX_LIMIT:
        raise ValueError("expected nonempty matrices with fewer than 2**31 elements")
    if type(precision_bits) is not int or not 1 <= precision_bits <= 31:
        raise ValueError("precision_bits must be an integer from 1 to 31")
    return get_impl_by_name("multimodal.resample_rows_u8", impl)(
        x, indices, weights, precision_bits=precision_bits
    )
