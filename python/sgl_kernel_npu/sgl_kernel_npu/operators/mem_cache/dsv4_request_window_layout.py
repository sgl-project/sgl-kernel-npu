"""Build DeepSeek-V4.1 request-window query and history layout metadata."""

from __future__ import annotations

from typing import Optional

import torch

from ..utils.registry import get_impl_by_name, register_impl, register_operator

_OP = "mem_cache.build_request_window_layout"

_triton_fn = None
_torch_native_fn = None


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
