"""Write each speculative convolution window into its intermediate state slot."""

import torch

from ..utils.registry import get_impl_by_name, register_impl, register_operator

OP = "mamba.store_verify_windows"
_triton_fn = None
_torch_native_fn = None


def _has_disjoint_windows(cache, window_size):
    # Check the tighter axis first so either slots or steps can be contiguous.
    span = window_size
    for stride, size in sorted(zip(cache.stride()[:2], cache.shape[:2])):
        if size <= 1:
            continue
        if stride < span:
            return False
        span += (size - 1) * stride
    return True


def _valid_mask_shape(valid, rows, width):
    return valid.shape in ((rows, width), (rows * width,))


def can_use_store_verify_windows(source, valid, cache, width, destinations) -> bool:
    """Check the source and scratch strides for four speculative convolution windows."""
    if source.ndim != 3 or cache.ndim != 4:
        return False
    rows, channels, time = source.shape
    state = time - width
    block = 128
    return not (
        width != 4
        or state != 9
        or channels % block
        or not channels
        or source.dtype != torch.bfloat16
        or not source.is_contiguous()
        or cache.device != source.device
        or cache.dtype not in (torch.bfloat16, torch.float32)
        or cache.shape[1] < width
        or cache.shape[2:] != (channels, state)
        or cache.stride(-1) != 1
        or cache.stride(-2) != state
        or not _has_disjoint_windows(cache, channels * state)
        or valid.dtype != torch.bool
        or valid.device != source.device
        or not _valid_mask_shape(valid, rows, width)
        or not valid.is_contiguous()
        or (destinations is None and cache.shape[0] < rows)
        or (
            destinations is not None
            and (
                destinations.shape != (rows,)
                or destinations.dtype not in (torch.int32, torch.int64)
                or destinations.device != source.device
                or not destinations.is_contiguous()
            )
        )
    )


@register_impl(OP, "auto")
@register_impl(OP, "triton")
def _triton_impl(source, valid, cache, width, destinations, *, skip_slot_zero=False):
    global _triton_fn
    if not can_use_store_verify_windows(source, valid, cache, width, destinations):
        raise ValueError(
            "Expected source [R,C,S+W], valid [R,W] or [R*W], "
            "and non-overlapping scratch [slots,steps,C,S]"
        )
    if _triton_fn is None:
        from ...implementation.triton.mamba.store_verify_windows import (
            store_verify_windows,
        )

        _triton_fn = store_verify_windows
    return _triton_fn(
        source, valid, cache, width, destinations, skip_slot_zero=skip_slot_zero
    )


@register_impl(OP, "torch_native")
def _torch_native_impl(
    source, valid, cache, width, destinations, *, skip_slot_zero=False
):
    global _torch_native_fn
    if not _valid_mask_shape(valid, source.shape[0], width):
        raise ValueError("Expected valid [R,W] or [R*W]")
    if _torch_native_fn is None:
        from ...implementation.torch_native.mamba.store_verify_windows import (
            store_verify_windows,
        )

        _torch_native_fn = store_verify_windows
    return _torch_native_fn(
        source, valid, cache, width, destinations, skip_slot_zero=skip_slot_zero
    )


@register_operator(OP)
def store_verify_windows(
    source, valid, cache, width, destinations, *, skip_slot_zero=False, impl="auto"
):
    """Store four PLE verify windows in place. By default, use Triton.

    Read BF16 source [R, C, 13] and a boolean mask [R, 4] or [4 * R]. Write
    BF16 or FP32 cache [slots, steps, C, 9] at the first four steps.
    width must be 4. destinations is None or an int32/int64 vector of R
    distinct in-range cache slots. With skip_slot_zero=True, explicit zero
    indices may repeat and leave slot 0 untouched. Direct writes are unchanged.
    Invalid steps in written slots write zeros. Return None.
    """
    return get_impl_by_name(OP, impl)(
        source, valid, cache, width, destinations, skip_slot_zero=skip_slot_zero
    )
