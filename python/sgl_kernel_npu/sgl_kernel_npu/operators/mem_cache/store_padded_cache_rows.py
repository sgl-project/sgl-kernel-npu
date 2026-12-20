"""In-place BF16 cache writes with a reserved padding row."""

import torch

from ..utils.registry import get_impl_by_name, register_impl, register_operator

_OP = "mem_cache.store_padded_cache_rows"
_triton_fn = None
_torch_native_fn = None


@register_impl(_OP, "auto")
@register_impl(_OP, "triton")
def _triton_impl(cache, slots, rows, paired_cache):
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.mem_cache.store_padded_cache_rows import (
            store_padded_cache_rows,
        )

        _triton_fn = store_padded_cache_rows
    return _triton_fn(cache, slots, rows, paired_cache)


@register_impl(_OP, "torch_native")
def _torch_native_impl(cache, slots, rows, paired_cache):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.mem_cache.store_padded_cache_rows import (
            store_padded_cache_rows,
        )

        _torch_native_fn = store_padded_cache_rows
    return _torch_native_fn(cache, slots, rows, paired_cache)


@register_operator(_OP)
def store_padded_cache_rows(cache, slots, rows, *, paired_cache=None, impl="auto"):
    """Write BF16 cache rows and optionally maintain two copies per slot.

    Args:
        cache (torch.Tensor): Contiguous writable BF16 [capacity, width] with
            one reserved row at index zero. Width must be in [1, 1024].
        slots (torch.Tensor): Contiguous int32/int64 [tokens]. Nonpositive
            slots denote padding. Positive slots must be distinct and less
            than capacity. Slot values are not checked on the host.
        rows (torch.Tensor): BF16 [tokens, width] with unit inner stride, on
            the same device as cache and slots. Must not overlap cache.
        paired_cache (torch.Tensor, optional): Contiguous BF16 [2 * capacity,
            width] on the same device, in separate storage. For each updated
            slot s, write the same value at 2*s and 2*s+1, including padding.
        impl (str): "auto" (Triton), "triton" or "torch_native".

    Returns:
        None. Unaddressed rows, including slot zero without padding, are unchanged.
    """
    if cache.dtype != torch.bfloat16 or rows.dtype != torch.bfloat16:
        raise TypeError("cache and rows must be bfloat16")
    if slots.dtype not in (torch.int32, torch.int64):
        raise TypeError("slots must be int32 or int64")
    if cache.device != rows.device or cache.device != slots.device:
        raise ValueError("cache, slots and rows must share a device")
    if cache.ndim != 2 or not cache.is_contiguous() or not cache.shape[0]:
        raise ValueError("cache must be a contiguous matrix with a reserved row")
    if not 1 <= cache.shape[1] <= 1024:
        raise ValueError("cache width must be in [1, 1024]")
    if slots.ndim != 1 or not slots.is_contiguous():
        raise ValueError("slots must be a contiguous vector")
    if rows.shape != (slots.numel(), cache.shape[1]) or rows.stride(1) != 1:
        raise ValueError("rows must have shape [tokens, width] and unit inner stride")
    if paired_cache is not None:
        if paired_cache.dtype != cache.dtype:
            raise TypeError("paired_cache must be bfloat16")
        if (
            paired_cache.device != cache.device
            or paired_cache.shape != (2 * cache.shape[0], cache.shape[1])
            or not paired_cache.is_contiguous()
        ):
            raise ValueError(
                "paired_cache must be a contiguous [2 * capacity, width] matrix on the cache device"
            )
        storage = paired_cache.untyped_storage().data_ptr()
        if any(
            source.untyped_storage().data_ptr() == storage
            for source in (cache, slots, rows)
        ):
            raise ValueError("paired_cache must have separate storage")
    return get_impl_by_name(_OP, impl)(cache, slots, rows, paired_cache)
