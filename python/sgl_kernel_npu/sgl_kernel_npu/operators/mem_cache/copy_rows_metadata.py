"""Build the descriptors for valid host KV row copies."""

import torch

from ..utils.registry import get_impl_by_name, register_impl, register_operator

_OP = "mem_cache.copy_rows_metadata"


_triton_fn = None
_torch_native_fn = None


@register_impl(_OP, "auto")
@register_impl(_OP, "triton")
def _triton_impl(*args, **kwargs):
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.mem_cache.copy_rows_metadata import (
            copy_rows_metadata,
        )

        _triton_fn = copy_rows_metadata
    return _triton_fn(*args, **kwargs)


@register_impl(_OP, "torch_native")
def _torch_native_impl(*args, **kwargs):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.mem_cache.copy_rows_metadata import (
            copy_rows_metadata,
        )

        _torch_native_fn = copy_rows_metadata
    return _torch_native_fn(*args, **kwargs)


@register_operator(_OP)
def copy_rows_metadata(
    sources, destinations, source_rows, destination_rows, valid, *, impl="auto"
):
    """Build the descriptors for valid host KV row copies."""
    if len(sources) != 2 or len(destinations) != 2:
        raise ValueError("copy descriptors require split CKV and KPE components")
    shape = (source_rows.numel(),)
    if (
        source_rows.shape != shape
        or destination_rows.shape != shape
        or valid.shape != shape
    ):
        raise ValueError(
            "source_rows, destination_rows and valid must be vectors of equal length"
        )
    if (
        source_rows.dtype not in (torch.int32, torch.int64)
        or destination_rows.dtype not in (torch.int32, torch.int64)
        or valid.dtype != torch.bool
    ):
        raise ValueError("row indices must be int32 or int64 and valid must be bool")
    if any(tensor.device != source_rows.device for tensor in (destination_rows, valid)):
        raise ValueError("row indices and valid must share a device")
    for source, destination in zip(sources, destinations, strict=True):
        if (
            source.shape[-1] * source.element_size()
            != destination.shape[-1] * destination.element_size()
        ):
            raise ValueError("source and destination byte widths must match")
    return get_impl_by_name(_OP, impl)(
        sources, destinations, source_rows, destination_rows, valid
    )
