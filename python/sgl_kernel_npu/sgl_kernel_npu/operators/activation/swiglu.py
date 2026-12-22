"""Public swiglu operator."""

import torch
import torch_npu

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_OP_NAME = "activation.swiglu"
_torch_native_fn = None


def _cce_swiglu_available() -> bool:
    return hasattr(torch.ops, "cce") and hasattr(torch.ops.cce, "swiglu_bf16")


@register_impl(_OP_NAME, "cce", supported_generations={Generation.ARCH22, Generation.ARCH35})
@register_impl(_OP_NAME, "auto", supported_generations={Generation.ARCH35})
def _cce_impl(input, dim=-1):
    if (
        _cce_swiglu_available()
        and isinstance(input, torch.Tensor)
        and input.device.type == "npu"
        and input.dtype == torch.bfloat16
        and input.ndim >= 1
        and (dim == -1 or dim == input.ndim - 1)
        and input.shape[-1] > 0
        and (input.shape[-1] % 128) == 0
    ):
        return torch.ops.cce.swiglu_bf16(input)
    return torch_npu.npu_swiglu(input, dim)


@register_impl(_OP_NAME, "auto", supported_generations={Generation.ARCH22})
@register_impl(_OP_NAME, "ops-nn")
def _torch_npu_impl(input, dim=-1):
    return torch_npu.npu_swiglu(input, dim)


@register_impl(_OP_NAME, "torch_native")
def _torch_native_impl(input, dim=-1):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.activation.swiglu import swiglu

        _torch_native_fn = swiglu
    return _torch_native_fn(input, dim)


@register_operator(_OP_NAME)
def swiglu(input, dim=-1, *, impl="auto"):
    """Split a floating-point input in half along an even-sized dim.

    The output is SiLU(left) * right with half the size along dim.
    auto selects ops-nn.
    """
    return get_impl_by_name(_OP_NAME, impl)(input, dim)
