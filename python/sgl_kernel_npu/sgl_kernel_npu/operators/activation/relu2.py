"""Public ReLU-squared activation operator."""

from ..utils.registry import get_impl_by_name, register_impl, register_operator

_torch_native_fn = None


@register_impl("activation.relu2", "auto")
@register_impl("activation.relu2", "ops-nn")
def _ops_nn_impl(x):
    import torch

    return torch.ops.npu.relu2(x)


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

    ``auto`` selects ``ops-nn`` (CANN built-in ``aclnnSquaredRelu``), without
    automatic fallback. Both implementations compute in FP32 and return a new
    tensor, leaving the input unchanged. Negative values map to zero. Scalars,
    empty tensors and non-contiguous inputs are supported.

    Args:
        x: FP32, FP16 or BF16 tensor on an NPU, any shape.
        impl: Keyword-only implementation name: auto, ops-nn, or torch_native.

    Returns:
        A tensor with x's shape, dtype and device.
    """
    return get_impl_by_name("activation.relu2", impl)(x)
