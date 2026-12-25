"""Fixed-width greedy block verification from resolved target IDs."""

import torch

from ..utils.registry import get_impl_by_name, register_impl, register_operator

_OP = "sample.greedy_verify_tail"
_triton_fn = None
_torch_native_fn = None


@register_impl(_OP, "auto")
@register_impl(_OP, "triton")
def _triton_impl(*args):
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.sample.greedy_verify_tail import (
            greedy_verify_tail,
        )

        _triton_fn = greedy_verify_tail
    return _triton_fn(*args)


@register_impl(_OP, "torch_native")
def _torch_native_impl(*args):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.sample.greedy_verify_tail import (
            greedy_verify_tail,
        )

        _torch_native_fn = greedy_verify_tail
    return _torch_native_fn(*args)


@register_operator(_OP)
def greedy_verify_tail(
    candidates, target_predict, draft_tokens, prefix_lens, *, impl="auto"
):
    """Accept the matching draft prefix, then emit one bonus and zero the tail.

    Args:
        candidates: Int64 [batch, width] including the current token in column zero.
        target_predict: Int64 [batch, width] target predictions in global ID space.
        draft_tokens: Int64 [batch, width - 1] source for accepted output tokens.
        prefix_lens: Int32 or int64 [batch] sequence lengths before verification.
        impl: "auto" (Triton on NPU), "triton", or "torch_native".

    Returns:
        Matching draft counts (int32), bonus IDs (int64), zero trim counts (int32),
        accepted lengths including the bonus (int32), updated sequence lengths
        (prefix dtype), and int64 output tokens of shape [batch, width]. The first
        five outputs have shape [batch]. All outputs are newly allocated.
    """
    if candidates.ndim != 2 or not 2 <= candidates.shape[1] <= 16:
        raise ValueError("expected [batch, width] candidates with width in [2, 16]")
    batch, width = candidates.shape
    if target_predict.shape != candidates.shape or draft_tokens.shape != (
        batch,
        width - 1,
    ):
        raise ValueError("target and draft shapes must match the verify window")
    if prefix_lens.shape != (batch,):
        raise ValueError("expected one prefix length per request")
    if prefix_lens.dtype not in (torch.int32, torch.int64):
        raise TypeError("prefix lengths must be int32 or int64")
    for tokens in (candidates, target_predict, draft_tokens):
        if tokens.device != prefix_lens.device:
            raise ValueError("all inputs must be on one device")
        if tokens.dtype != torch.int64:
            raise TypeError("token IDs must be int64")
        if tokens.stride(1) != 1:
            raise ValueError("token matrices must have unit column stride")
    return get_impl_by_name(_OP, impl)(
        candidates, target_predict, draft_tokens, prefix_lens
    )
