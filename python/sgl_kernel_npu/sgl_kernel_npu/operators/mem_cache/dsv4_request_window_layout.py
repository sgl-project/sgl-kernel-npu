"""Build DeepSeek-V4.1 request-window query and history layout metadata."""

from __future__ import annotations

from typing import Optional

import torch

from ..utils.registry import get_impl_by_name, register_impl, register_operator

_OP = "mem_cache.build_request_window_layout"
_DIRECT_OP = "mem_cache.build_direct_request_window_layout"

_triton_fn = None
_torch_native_fn = None
_direct_triton_fn = None
_direct_torch_native_fn = None


@register_impl(_OP, "auto")
@register_impl(_OP, "triton")
def _triton_impl(*args, **kwargs):
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.mem_cache.dsv4_request_window_layout import (
            build_request_window_layout,
        )

        _triton_fn = build_request_window_layout
    return _triton_fn(*args, **kwargs)


@register_impl(_OP, "torch_native")
def _torch_native_impl(*args, **kwargs):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.mem_cache.dsv4_request_window_layout import (
            build_request_window_layout,
        )

        _torch_native_fn = build_request_window_layout
    return _torch_native_fn(*args, **kwargs)


@register_impl(_DIRECT_OP, "auto")
@register_impl(_DIRECT_OP, "triton")
def _direct_triton_impl(*args, **kwargs):
    global _direct_triton_fn
    if _direct_triton_fn is None:
        from ...implementation.triton.mem_cache.dsv4_request_window_layout import (
            build_direct_request_window_layout,
        )

        _direct_triton_fn = build_direct_request_window_layout
    return _direct_triton_fn(*args, **kwargs)


@register_impl(_DIRECT_OP, "torch_native")
def _direct_torch_native_impl(*args, **kwargs):
    global _direct_torch_native_fn
    if _direct_torch_native_fn is None:
        from ...implementation.torch_native.mem_cache.dsv4_request_window_layout import (
            build_direct_request_window_layout,
        )

        _direct_torch_native_fn = build_direct_request_window_layout
    return _direct_torch_native_fn(*args, **kwargs)


@register_operator(_OP)
def build_request_window_layout(
    req: torch.Tensor,
    pos: torch.Tensor,
    group: torch.Tensor,
    first: torch.Tensor,
    last: torch.Tensor,
    *,
    zero_row: int,
    window: int = 128,
    capacity: int = 256,
    floor: Optional[torch.Tensor] = None,
    num_groups: Optional[int] = None,
    padded_rows: Optional[int] = None,
    impl: str = "auto",
) -> dict:
    """Build per-query window indices and history staging metadata on NPU."""
    n = pos.numel()
    if n == 0:
        raise ValueError("request-window layout needs at least one query")
    for name, tensor in (
        ("req", req),
        ("pos", pos),
        ("group", group),
        ("first", first),
        ("last", last),
    ):
        if tensor.ndim != 1 or tensor.numel() != n:
            raise ValueError(f"{name} must be a 1D tensor of length {n}")
        if tensor.device != pos.device:
            raise ValueError(f"{name} must share pos's device")
    if floor is not None:
        if floor.ndim != 1 or floor.numel() != n:
            raise ValueError(f"floor must be a 1D tensor of length {n}")
        if floor.device != pos.device:
            raise ValueError("floor must share pos's device")
    if window <= 0 or capacity <= 0:
        raise ValueError("window and capacity must be positive")
    return get_impl_by_name(_OP, impl)(
        req,
        pos,
        group,
        first,
        last,
        zero_row=zero_row,
        window=window,
        capacity=capacity,
        floor=floor,
        num_groups=num_groups,
        padded_rows=padded_rows,
    )


@register_operator(_DIRECT_OP)
def build_direct_request_window_layout(
    slots: torch.Tensor,
    row_req: torch.Tensor,
    pos: torch.Tensor,
    *,
    window: int = 128,
    capacity: int = 256,
    page_size: int = 128,
    num_slots: int,
    sink_row: int,
    floor: Optional[torch.Tensor] = None,
    live: Optional[torch.Tensor] = None,
    live_req: Optional[torch.Tensor] = None,
    impl: str = "auto",
) -> dict:
    """Build direct-ring per-query indices, write slots, and ring page table."""
    n = pos.numel()
    bs = slots.numel()
    if n == 0:
        raise ValueError("direct request-window layout needs at least one query")
    if bs == 0:
        raise ValueError("direct request-window layout needs at least one slot")
    if slots.ndim != 1 or slots.device != pos.device:
        raise ValueError("slots must be a 1D tensor on pos's device")
    for name, tensor in (("row_req", row_req), ("pos", pos)):
        if tensor.ndim != 1 or tensor.numel() != n:
            raise ValueError(f"{name} must be a 1D tensor of length {n}")
        if tensor.device != pos.device:
            raise ValueError(f"{name} must share pos's device")
    for name, tensor, expected in (
        ("floor", floor, n),
        ("live", live, n),
        ("live_req", live_req, bs),
    ):
        if tensor is not None:
            if tensor.ndim != 1 or tensor.numel() != expected:
                raise ValueError(f"{name} must be a 1D tensor of length {expected}")
            if tensor.device != pos.device:
                raise ValueError(f"{name} must share pos's device")
    if window <= 0 or capacity <= 0 or page_size <= 0 or capacity % page_size != 0:
        raise ValueError("window, capacity, and page_size must be positive and aligned")
    if num_slots <= 0 or sink_row < 0:
        raise ValueError("num_slots must be positive and sink_row non-negative")
    return get_impl_by_name(_DIRECT_OP, impl)(
        slots,
        row_req,
        pos,
        window=window,
        capacity=capacity,
        page_size=page_size,
        num_slots=num_slots,
        sink_row=sink_row,
        floor=floor,
        live=live,
        live_req=live_req,
    )
