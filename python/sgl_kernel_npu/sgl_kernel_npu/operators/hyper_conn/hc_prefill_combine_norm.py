"""Return the combined BF16 HC residual rows and their grouped Gemma RMSNorm."""

import torch

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

OP = "hyper_conn.hc_prefill_combine_norm"
_triton_fn = None
_torch_native_fn = None


def can_use_hc_prefill_combine_norm(
    residual, block_output, injection_logits, norm_weight, hc_count
) -> bool:
    """Check the four-stream layout used by the fused HC combine and norm."""
    if residual.ndim != 2:
        return False
    rows, width = residual.shape
    return not (
        hc_count != 4
        or width != 10240
        or residual.dtype != torch.bfloat16
        or block_output.dtype != torch.bfloat16
        or injection_logits.dtype != torch.float32
        or norm_weight.dtype != torch.bfloat16
        or block_output.shape != (rows, 2560)
        or injection_logits.shape != (rows, 4)
        or norm_weight.numel() not in (2560, width)
        or not norm_weight.is_contiguous()
        or any(t.stride(1) != 1 for t in (residual, block_output, injection_logits))
        or any(
            t.device != residual.device
            for t in (block_output, injection_logits, norm_weight)
        )
    )


@register_impl(OP, "auto", supported_generations={Generation.ARCH22})
@register_impl(OP, "triton", supported_generations={Generation.ARCH22})
def _triton_impl(residual, block_output, injection_logits, norm_weight, eps, hc_count):
    global _triton_fn
    if not can_use_hc_prefill_combine_norm(
        residual, block_output, injection_logits, norm_weight, hc_count
    ):
        raise ValueError(
            "Expected four BF16 residual streams of width 2560 and FP32 gates on one device"
        )
    if _triton_fn is None:
        from ...implementation.triton.hyper_conn.hc_prefill_combine_norm import (
            hc_prefill_combine_norm,
        )

        _triton_fn = hc_prefill_combine_norm
    return _triton_fn(
        residual, block_output, injection_logits, norm_weight, eps, hc_count
    )


@register_impl(OP, "torch_native", supported_generations={Generation.ARCH22})
def _torch_native_impl(
    residual, block_output, injection_logits, norm_weight, eps, hc_count
):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.hyper_conn.hc_prefill_combine_norm import (
            hc_prefill_combine_norm,
        )

        _torch_native_fn = hc_prefill_combine_norm
    return _torch_native_fn(
        residual, block_output, injection_logits, norm_weight, eps, hc_count
    )


@register_operator(OP)
def hc_prefill_combine_norm(
    residual, block_output, injection_logits, norm_weight, eps, hc_count, *, impl="auto"
):
    """Return the combined BF16 HC residual rows and their grouped Gemma RMSNorm."""
    return get_impl_by_name(OP, impl)(
        residual, block_output, injection_logits, norm_weight, eps, hc_count
    )
