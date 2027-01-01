"""Fused DeepSeek-V4.1 request-window state <-> workspace row copy and commit ops."""

from __future__ import annotations

import torch

from ..utils.registry import get_impl_by_name, register_impl, register_operator

_COPY_OP = "mem_cache.copy_request_window_rows"
_COMMIT_OP = "mem_cache.commit_request_window_rows"

_triton_copy_fn = None
_torch_copy_fn = None
_triton_commit_fn = None
_torch_commit_fn = None


@register_impl(_COPY_OP, "auto")
@register_impl(_COPY_OP, "triton")
def _triton_copy_impl(*args, **kwargs):
    global _triton_copy_fn
    if _triton_copy_fn is None:
        from ...implementation.triton.mem_cache.dsv4_request_window_copy import (
            copy_request_window_rows,
        )

        _triton_copy_fn = copy_request_window_rows
    return _triton_copy_fn(*args, **kwargs)


@register_impl(_COPY_OP, "torch_native")
def _torch_copy_impl(*args, **kwargs):
    global _torch_copy_fn
    if _torch_copy_fn is None:
        from ...implementation.torch_native.mem_cache.dsv4_request_window_copy import (
            copy_request_window_rows,
        )

        _torch_copy_fn = copy_request_window_rows
    return _torch_copy_fn(*args, **kwargs)


@register_impl(_COMMIT_OP, "auto")
@register_impl(_COMMIT_OP, "triton")
def _triton_commit_impl(*args, **kwargs):
    global _triton_commit_fn
    if _triton_commit_fn is None:
        from ...implementation.triton.mem_cache.dsv4_request_window_copy import (
            commit_request_window_rows,
        )

        _triton_commit_fn = commit_request_window_rows
    return _triton_commit_fn(*args, **kwargs)


@register_impl(_COMMIT_OP, "torch_native")
def _torch_commit_impl(*args, **kwargs):
    global _torch_commit_fn
    if _torch_commit_fn is None:
        from ...implementation.torch_native.mem_cache.dsv4_request_window_copy import (
            commit_request_window_rows,
        )

        _torch_commit_fn = commit_request_window_rows
    return _torch_commit_fn(*args, **kwargs)


def _validate_row_buffers(src: torch.Tensor, dst: torch.Tensor) -> None:
    if src.ndim < 2 or dst.ndim < 2:
        raise ValueError("src and dst must have at least 2 dimensions")
    if src.device != dst.device:
        raise ValueError("src and dst must share a device")
    if not src.is_contiguous() or not dst.is_contiguous():
        raise ValueError("src and dst must be contiguous")
    if src.shape[-1] * src.element_size() != dst.shape[-1] * dst.element_size():
        raise ValueError("src and dst row byte widths must match")


def _validate_index_vectors(device: torch.device, *vectors: torch.Tensor) -> None:
    n = vectors[0].numel()
    for vec in vectors:
        if vec.ndim != 1 or vec.numel() != n:
            raise ValueError(f"index vectors must be 1D with equal length {n}")
        if vec.dtype not in (torch.int32, torch.int64):
            raise ValueError("index vectors must be int32 or int64")
        if vec.device != device:
            raise ValueError("index vectors must match buffer device")


@register_operator(_COPY_OP)
def copy_request_window_rows(
    src: torch.Tensor,
    dst: torch.Tensor,
    src_loc: torch.Tensor,
    dst_loc: torch.Tensor,
    *,
    impl: str = "auto",
) -> None:
    """Copy staged history rows from state[layer] into workspace without temporaries."""
    _validate_row_buffers(src, dst)
    _validate_index_vectors(src.device, src_loc, dst_loc)
    return get_impl_by_name(_COPY_OP, impl)(src, dst, src_loc, dst_loc)


@register_operator(_COMMIT_OP)
def commit_request_window_rows(
    src: torch.Tensor,
    dst: torch.Tensor,
    tags: torch.Tensor,
    write_loc: torch.Tensor,
    req: torch.Tensor,
    pos: torch.Tensor,
    commit_mask: torch.Tensor,
    *,
    capacity: int,
    impl: str = "auto",
) -> None:
    """Copy kept workspace rows into per-request rings and update tags in one kernel."""
    _validate_row_buffers(src, dst)
    _validate_index_vectors(src.device, write_loc, req, pos)
    if (
        commit_mask.ndim != 1
        or commit_mask.numel() != write_loc.numel()
        or commit_mask.dtype not in (torch.bool, torch.uint8)
        or commit_mask.device != src.device
    ):
        raise ValueError(
            "commit_mask must be a 1D bool/uint8 tensor matching write_loc"
        )
    if capacity <= 0:
        raise ValueError("capacity must be positive")
    if tags.ndim != 1 or tags.device != src.device or not tags.is_contiguous():
        raise ValueError("tags must be a contiguous 1D tensor on src's device")
    return get_impl_by_name(_COMMIT_OP, impl)(
        src, dst, tags, write_loc, req, pos, commit_mask, capacity=capacity
    )
