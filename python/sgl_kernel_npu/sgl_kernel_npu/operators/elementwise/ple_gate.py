"""Return the gated value and its grouped Gemma RMSNorm for Qwen PLE."""

import torch

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

OP = "elementwise.ple_gate"
_triton_fn = None
_torch_native_fn = None


def can_use_ple_gate(key, value, hidden, norm_key_w, norm_query_w, norm_conv_w) -> bool:
    """Gate four BF16 streams using the same per-stream norm weights as eager PLE."""
    h, hc = 2560, 4
    if hidden.ndim != 2 or hidden.shape[1] != hc * h:
        return False
    num_tokens = hidden.shape[0]
    weights = (norm_key_w, norm_query_w, norm_conv_w)
    tensors = (key, value, hidden, *weights)
    return not (
        key.shape != hidden.shape
        or value.shape != (num_tokens, h)
        or not hidden.is_contiguous()
        or key.stride(1) != 1
        or value.stride(1) != 1
        or any(w.numel() != hc * h or not w.is_contiguous() for w in weights)
        or any(t.device != hidden.device or t.dtype != torch.bfloat16 for t in tensors)
    )


@register_impl(OP, "auto", supported_generations={Generation.ARCH22})
@register_impl(OP, "triton", supported_generations={Generation.ARCH22})
def _triton_impl(key, value, hidden, norm_key_w, norm_query_w, norm_conv_w, eps):
    global _triton_fn
    if not can_use_ple_gate(key, value, hidden, norm_key_w, norm_query_w, norm_conv_w):
        raise ValueError("PLE gate expects hidden [rows, 10240]")
    if _triton_fn is None:
        from ...implementation.triton.elementwise.ple_gate import ple_gate

        _triton_fn = ple_gate
    return _triton_fn(key, value, hidden, norm_key_w, norm_query_w, norm_conv_w, eps)


@register_impl(OP, "torch_native", supported_generations={Generation.ARCH22})
def _torch_native_impl(key, value, hidden, norm_key_w, norm_query_w, norm_conv_w, eps):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.elementwise.ple_gate import ple_gate

        _torch_native_fn = ple_gate
    return _torch_native_fn(
        key, value, hidden, norm_key_w, norm_query_w, norm_conv_w, eps
    )


@register_operator(OP)
def ple_gate(
    key, value, hidden, norm_key_w, norm_query_w, norm_conv_w, eps, *, impl="auto"
):
    """Return the gated value and its grouped Gemma RMSNorm for Qwen PLE."""
    return get_impl_by_name(OP, impl)(
        key, value, hidden, norm_key_w, norm_query_w, norm_conv_w, eps
    )
