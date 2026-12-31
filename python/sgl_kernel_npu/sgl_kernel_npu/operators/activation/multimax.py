"""Public multimax logit activation with explicit implementation selection."""

import torch

from ..utils.registry import get_impl_by_name, register_impl, register_operator

_OP_NAME = "activation.multimax"

_triton_fn = None
_torch_native_fn = None


@register_impl(_OP_NAME, "auto")
@register_impl(_OP_NAME, "triton")
def _triton_impl(x, ranges, ts):
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.activation.multimax import multimax

        _triton_fn = multimax
    return _triton_fn(x, ranges, ts)


@register_impl(_OP_NAME, "torch_native")
def _torch_native_impl(x, ranges, ts):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.activation.multimax import multimax

        _torch_native_fn = multimax
    return _torch_native_fn(x, ranges, ts)


def _validate(x, ranges, ts):
    if not isinstance(x, torch.Tensor):
        raise TypeError("x must be a torch.Tensor")
    if not isinstance(ranges, torch.Tensor) or not isinstance(ts, torch.Tensor):
        raise TypeError("ranges and ts must be torch.Tensors")
    if x.device.type != "npu":
        raise ValueError("multimax requires an NPU x tensor")
    if x.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"multimax supports bfloat16 and float32 x, got {x.dtype}")
    if ranges.dtype != torch.bfloat16 or ts.dtype != torch.bfloat16:
        raise ValueError(
            f"ranges and ts must be bfloat16, got {ranges.dtype} and {ts.dtype}"
        )
    if ranges.shape != (4,) or ts.shape != (4,):
        raise ValueError(
            "ranges and ts must each have shape (4,), got "
            f"{tuple(ranges.shape)} and {tuple(ts.shape)}"
        )
    if not ranges.is_contiguous() or not ts.is_contiguous():
        raise ValueError("ranges and ts must be contiguous")
    if ranges.device != x.device or ts.device != x.device:
        raise ValueError("x, ranges and ts must be on the same NPU device")


@register_operator(_OP_NAME)
def multimax(
    x: torch.Tensor,
    ranges: torch.Tensor,
    ts: torch.Tensor,
    *,
    impl: str = "auto",
) -> torch.Tensor:
    """Apply the ERNIE 5.5 Flash multimax logit transform.

    Computes
    ``y = x + t0*relu(r0-x) + t1*relu(x-r1) + t2*relu(r2-x)^2 + t3*relu(x-r3)^2``.
    All four branches read the original ``x``. For bfloat16 ``x`` every
    primitive is rounded to bfloat16 precision (round-to-nearest-even) before
    the next step, matching the eager spelling bit for bit. For float32 ``x``
    the whole expression stays in float32. The output has the same shape and
    dtype as ``x`` and the input is not modified.

    Args:
        x: BF16 or FP32 tensor on an NPU with any shape, including scalar and
            empty tensors. ``x`` must have ``torch.strided`` layout;
            non-contiguous views are supported.
        ranges: Contiguous BF16 tensor of shape ``(4,)`` on the same NPU device,
            with ``torch.strided`` layout, holding the four thresholds
            ``r0, r1, r2, r3`` in that order.
        ts: Contiguous BF16 tensor of shape ``(4,)`` on the same NPU device,
            with ``torch.strided`` layout, holding the four coefficients
            ``t0, t1, t2, t3`` in that order.
        impl: Keyword-only backend name, default ``"auto"``: ``auto``,
            ``triton`` or ``torch_native``. ``auto`` selects Triton.

    Returns:
        A newly allocated tensor with the same shape, dtype and device as
        ``x``. The Triton backend returns a contiguous output; ``torch_native``
        starts from ``x.clone()`` and follows its layout rules. Empty inputs
        return an empty tensor.

    Raises:
        TypeError: If ``x``, ``ranges`` or ``ts`` is not a ``torch.Tensor``.
        ValueError: If ``x`` is not an NPU BF16/FP32 tensor, if ``ranges`` or
            ``ts`` is not a contiguous BF16 tensor of shape ``(4,)``, or if the
            tensors are not on the same NPU device. ``torch.strided`` layout
            for ``x``, ``ranges`` and ``ts`` is a caller precondition and is
            not explicitly rejected.
    """
    _validate(x, ranges, ts)
    return get_impl_by_name(_OP_NAME, impl)(x, ranges, ts)
