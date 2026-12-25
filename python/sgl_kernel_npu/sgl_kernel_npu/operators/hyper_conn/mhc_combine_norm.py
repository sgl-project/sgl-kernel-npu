"""Combine four residual streams and apply RMSNorm with an optional post-mix."""

import math

import torch

from ..utils.grad import detach_tensors
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_OP = "hyper_conn.mhc_combine_norm"
_triton_fn = None
_torch_native_fn = None


@register_impl(_OP, "auto")
@register_impl(_OP, "triton")
def _triton_impl(*args):
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.hyper_conn.mhc_combine_norm import (
            mhc_combine_norm,
        )

        _triton_fn = mhc_combine_norm
    return _triton_fn(*args)


@register_impl(_OP, "torch_native")
def _torch_native_impl(*args):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.hyper_conn.mhc_combine_norm import (
            mhc_combine_norm,
        )

        _torch_native_fn = mhc_combine_norm
    return _torch_native_fn(*args)


@register_operator(_OP)
def mhc_combine_norm(
    residual,
    pre,
    norm_weight,
    eps,
    *,
    layer_output=None,
    post=None,
    comb=None,
    impl="auto",
):
    """Fold the supplied residual streams with pre, then normalize in FP32.

    Supply layer_output, post and comb together to update the residual first.
    This inference operator consumes the previous pre coefficients. It does
    not predict subsequent coefficients or own any stream synchronization.

    Args:
        residual (torch.Tensor): BF16 [tokens, 4, 5120].
        pre (torch.Tensor): FP32 [tokens, 4] coefficients for this fold.
        norm_weight (torch.Tensor): BF16 [5120] RMSNorm gain.
        eps (float): Positive RMSNorm epsilon.
        layer_output (torch.Tensor | None): BF16 [tokens, 5120].
        post (torch.Tensor | None): FP32 [tokens, 4] layer-output weights.
        comb (torch.Tensor | None): FP32 [tokens, 4, 4] indexed by source
            then destination stream.
        impl (str): "auto" (Triton), "triton" or "torch_native".

    Returns:
        A BF16 residual (aliases the input if no update is requested) and
        BF16 normalized [tokens, 5120]. Inputs must be contiguous on one NPU.
    """
    if residual.ndim != 3 or residual.shape[1:] != (4, 5120):
        raise ValueError("residual must have shape [tokens, 4, 5120]")
    tokens = residual.shape[0]
    if (layer_output is None) != (post is None) or (post is None) != (comb is None):
        raise ValueError("provide layer_output, post and comb together")
    if type(eps) not in (float, int) or not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be positive and finite")
    for name, tensor, shape, dtype in (
        ("residual", residual, (tokens, 4, 5120), torch.bfloat16),
        ("pre", pre, (tokens, 4), torch.float32),
        ("norm_weight", norm_weight, (5120,), torch.bfloat16),
        ("layer_output", layer_output, (tokens, 5120), torch.bfloat16),
        ("post", post, (tokens, 4), torch.float32),
        ("comb", comb, (tokens, 4, 4), torch.float32),
    ):
        if tensor is None and name in ("layer_output", "post", "comb"):
            continue
        if tensor is None or tensor.shape != shape or not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous with shape {shape}")
        if tensor.dtype != dtype:
            raise TypeError(f"{name} must have dtype {dtype}")
        if tensor.device != residual.device:
            raise ValueError(f"{name} must be on the same device as residual")
    inputs = detach_tensors(residual, pre, norm_weight, layer_output, post, comb)
    return get_impl_by_name(_OP, impl)(*inputs, float(eps))
