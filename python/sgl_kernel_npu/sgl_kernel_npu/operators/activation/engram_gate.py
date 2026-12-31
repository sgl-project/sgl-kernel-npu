"""Engram residual gate with optional projected queries and image bypass."""

import math

import torch

from ..utils.registry import get_impl_by_name, register_impl, register_operator

_OP = "activation.engram_gate"
_triton_fn = None
_torch_native_fn = None


@register_impl(_OP, "auto")
@register_impl(_OP, "triton")
def _triton_impl(*args):
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.activation.engram_gate import engram_gate

        _triton_fn = engram_gate
    return _triton_fn(*args)


@register_impl(_OP, "torch_native")
def _torch_native_impl(*args):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.activation.engram_gate import engram_gate

        _torch_native_fn = engram_gate
    return _torch_native_fn(*args)


@register_operator(_OP)
def engram_gate(
    residual,
    key_value,
    query_weight,
    key_weight,
    eps,
    clamp_value,
    *,
    query=None,
    input_ids=None,
    image_token_id=None,
    impl="auto",
):
    """Add a gated shared value to each independently normalized residual copy.

    Args:
        residual (torch.Tensor): BF16 [tokens, copies, width]. Width must be
            a multiple of 1024, up to 8192.
        key_value (torch.Tensor): BF16 [tokens, (copies + 1) * width] with
            one key per copy followed by one shared value.
        query_weight (torch.Tensor): BF16 or FP32 [copies, width].
        key_weight (torch.Tensor): BF16 or FP32 [copies, width].
        eps (float): Positive RMS normalization epsilon.
        clamp_value (float): Nonnegative lower bound before square root.
        query (torch.Tensor | None): Optional FP32 projected queries shaped
            like residual. Defaults to the residual itself.
        input_ids (torch.Tensor | None): Optional int32 or int64 [tokens].
        image_token_id (int | None): With input_ids, bypass matching tokens.
        impl (str): "auto" (Triton), "triton" or "torch_native".

    Returns:
        A new BF16 tensor shaped like residual. All inputs must be contiguous
        on the same device. A supplied query never changes the residual basis.
    """
    if residual.ndim != 3:
        raise ValueError("residual must have shape [tokens, copies, width]")
    tokens, copies, width = residual.shape
    if not copies or not 1024 <= width <= 8192 or width % 1024:
        raise ValueError(
            "expected positive copies and width 1024..8192 in steps of 1024"
        )
    if key_value.shape != (tokens, (copies + 1) * width):
        raise ValueError("key_value must hold one key per copy and a shared value")
    if residual.dtype != torch.bfloat16 or key_value.dtype != residual.dtype:
        raise TypeError("residual and key_value must be bfloat16")
    for weight in (query_weight, key_weight):
        if weight.shape != (copies, width):
            raise ValueError("weights must have shape [copies, width]")
        if weight.dtype not in (torch.float32, torch.bfloat16):
            raise TypeError("weights must be float32 or bfloat16")
    if query is not None and (
        query.shape != residual.shape or query.dtype != torch.float32
    ):
        raise ValueError("query must be float32 and match residual.shape")
    if (input_ids is None) != (image_token_id is None):
        raise ValueError("input_ids and image_token_id must be provided together")
    if input_ids is not None:
        if input_ids.shape != (tokens,) or input_ids.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise ValueError(
                "input_ids must be an int32 or int64 vector of length tokens"
            )
        if type(image_token_id) is not int or not 0 <= image_token_id < 2**31:
            raise ValueError("image_token_id must be a nonnegative int32")
    for tensor in (residual, key_value, query_weight, key_weight, query, input_ids):
        if tensor is not None and (
            not tensor.is_contiguous() or tensor.device != residual.device
        ):
            raise ValueError("all tensors must be contiguous and share a device")
    if type(eps) not in (float, int) or not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be positive and finite")
    if (
        type(clamp_value) not in (float, int)
        or not math.isfinite(clamp_value)
        or clamp_value < 0
    ):
        raise ValueError("clamp_value must be nonnegative and finite")
    return get_impl_by_name(_OP, impl)(
        residual,
        key_value,
        query_weight,
        key_weight,
        float(eps),
        float(clamp_value),
        residual if query is None else query,
        input_ids,
        image_token_id,
    )
