"""Public ReLU-squared activation operator."""

from ..utils.registry import get_impl_by_name, register_impl, register_operator

_triton_fn = None
_torch_native_fn = None


@register_impl("activation.relu2", "auto")
@register_impl("activation.relu2", "triton")
def _triton_impl(x):
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.activation.relu2 import relu2

        _triton_fn = relu2
    return _triton_fn(x)


@register_impl("activation.relu2", "torch_native")
def _torch_native_impl(x):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.activation.relu2 import relu2

        _torch_native_fn = relu2
    return _torch_native_fn(x)


@register_operator("activation.relu2")
def relu2(x, *, impl="auto"):
    """Return ``relu(x) ** 2`` elementwise.

    ``auto`` selects the Triton implementation without automatic fallback.
    Both implementations compute in FP32 and return a new tensor, leaving
    the input unchanged. Negative values map to zero. Scalars, empty
    tensors and non-contiguous inputs are supported. The Triton backend
    provides forward execution for inference.

    Args:
        x: FP32, FP16 or BF16 tensor on an NPU, any shape.
        impl: Keyword-only implementation name: auto, triton or torch_native.

    Returns:
        A tensor with x's shape, dtype and device.
    """
    return get_impl_by_name("activation.relu2", impl)(x)
