"""Prepare routed rows for the two MegaMoE input layouts."""

import math

import torch

from ..utils.registry import get_impl_by_name, register_impl, register_operator

_OP = "moe.prepare_mega_moe_inputs"
_triton_fn = None
_torch_native_fn = None


@register_impl(_OP, "auto")
@register_impl(_OP, "triton")
def _triton_impl(hidden_states, topk_ids, topk_weights, capacity, weight_scale):
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.moe.prepare_mega_moe_inputs import (
            prepare_mega_moe_inputs,
        )

        _triton_fn = prepare_mega_moe_inputs
    return _triton_fn(hidden_states, topk_ids, topk_weights, capacity, weight_scale)


@register_impl(_OP, "torch_native")
def _torch_native_impl(hidden_states, topk_ids, topk_weights, capacity, weight_scale):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.moe.prepare_mega_moe_inputs import (
            prepare_mega_moe_inputs,
        )

        _torch_native_fn = prepare_mega_moe_inputs
    return _torch_native_fn(
        hidden_states, topk_ids, topk_weights, capacity, weight_scale
    )


@register_operator(_OP)
def prepare_mega_moe_inputs(
    hidden_states,
    topk_ids,
    topk_weights,
    *,
    capacity=None,
    weight_scale=1.0,
    impl="auto"
):
    """Sanitize and pad activations and routes without running a collective.

    A row is active if its IDs are all nonnegative and any original weight
    is nonzero. Inactive and added rows receive IDs 0..top_k-1 and zero weights.

    Args:
        hidden_states (torch.Tensor): BF16 [tokens, hidden], hidden in [1, 16384].
        topk_ids (torch.Tensor): int32/int64 [tokens, top_k], top_k in [1, 16].
            IDs must fit in int32. Active IDs must be distinct and in range.
        topk_weights (torch.Tensor): FP32, BF16 or FP16 [tokens, top_k]. All
            inputs must share a device and have unit inner stride.
        capacity (int | None): Positive output row count for the active-mask
            layout, at least tokens. Omit for local rows with one empty-rank
            dummy. At most 4096 output rows are supported.
        weight_scale (float): Finite multiplier applied once after testing
            activity. Leave at 1.0 for already scaled routing weights.
        impl (str): "auto" (Triton), "triton" or "torch_native".

    Returns:
        Contiguous activations, int32 IDs, float32 weights and an int8 active
        vector for the capacity layout or None for local rows. Capacity mode
        preserves existing inactive activations and may reuse hidden_states.
        Local mode clears inactive activations. Added activations are zero.
    """
    if hidden_states.ndim != 2 or not 1 <= hidden_states.shape[1] <= 16384:
        raise ValueError("hidden_states must be a matrix with width in [1, 16384]")
    tokens = hidden_states.shape[0]
    if topk_ids.ndim != 2 or topk_weights.shape != topk_ids.shape:
        raise ValueError("topk_ids and topk_weights must be matching matrices")
    if topk_ids.shape[0] != tokens or not 1 <= topk_ids.shape[1] <= 16:
        raise ValueError(
            "topk_ids must have shape [tokens, top_k] with top_k in [1, 16]"
        )
    if hidden_states.dtype != torch.bfloat16:
        raise TypeError("hidden_states must be bfloat16")
    if topk_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("topk_ids must be int32 or int64")
    if topk_weights.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise TypeError("topk_weights must be bfloat16, float16 or float32")
    if (
        hidden_states.device != topk_ids.device
        or topk_weights.device != topk_ids.device
    ):
        raise ValueError("all inputs must share a device")
    if any(tensor.stride(1) != 1 for tensor in (hidden_states, topk_ids, topk_weights)):
        raise ValueError("all inputs must have unit inner stride")
    if tokens > 4096 or (
        capacity is not None
        and (type(capacity) is not int or not max(tokens, 1) <= capacity <= 4096)
    ):
        raise ValueError("capacity must cover all input rows and be in [1, 4096]")
    if type(weight_scale) not in (int, float) or not math.isfinite(weight_scale):
        raise ValueError("weight_scale must be a finite number")
    return get_impl_by_name(_OP, impl)(
        hidden_states, topk_ids, topk_weights, capacity, float(weight_scale)
    )
