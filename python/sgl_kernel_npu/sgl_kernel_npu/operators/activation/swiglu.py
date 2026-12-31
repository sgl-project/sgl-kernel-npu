"""Public swiglu operator."""

import torch_npu

from ..utils.buffers import check_disjoint, check_input, check_tensor
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_OP_NAME = "activation.swiglu"
_torch_native_fn = None
_triton_fn = None


@register_impl(_OP_NAME, "auto")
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


@register_impl(_OP_NAME, "triton")
def _triton_impl(input, dim=-1, *, out=None):
    if dim not in (-1, 1):
        raise ValueError("Triton SwiGLU splits only the last dimension")
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.activation.swiglu import swiglu

        _triton_fn = swiglu
    return _triton_fn(input, out=out)


@register_operator(_OP_NAME)
def swiglu(input, dim=-1, *, out=None, impl="auto"):
    """Split a floating-point input in half along an even-sized dim.

    The output is SiLU(left) * right with half the size along dim.
    auto selects ops-nn. The opt-in Triton backend rounds SiLU to BF16
    before multiplication and can write directly to a contiguous output.
    """
    fn = get_impl_by_name(_OP_NAME, impl)
    if impl != "triton":
        if out is not None:
            raise ValueError("out requires impl='triton'")
        return fn(input, dim)

    check_input(input)
    rows, width = input.shape
    if width % 2:
        raise ValueError("Triton SwiGLU requires an even last dimension")
    if out is not None:
        check_tensor("out", out, (rows, width // 2), input.dtype, input.device)
        check_disjoint((out,), input)
    return fn(input, dim, out=out)
