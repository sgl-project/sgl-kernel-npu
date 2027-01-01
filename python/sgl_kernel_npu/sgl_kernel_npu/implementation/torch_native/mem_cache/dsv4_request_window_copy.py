"""PyTorch reference for DeepSeek-V4.1 request-window row copy and commit."""

from __future__ import annotations

import torch


def _byte_row_view(buf: torch.Tensor) -> torch.Tensor:
    return buf.view(torch.uint8).reshape(-1, buf.shape[-1] * buf.element_size())


def copy_request_window_rows(
    src: torch.Tensor,
    dst: torch.Tensor,
    src_loc: torch.Tensor,
    dst_loc: torch.Tensor,
) -> None:
    """Reference gather-scatter copy matching the Triton-Ascend kernel."""
    if src_loc.numel() == 0:
        return
    src_rows = _byte_row_view(src)
    dst_rows = _byte_row_view(dst)
    dst_rows.index_copy_(
        0,
        dst_loc.to(torch.int64),
        src_rows.index_select(0, src_loc.to(torch.int64)),
    )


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
) -> None:
    """Reference workspace-to-ring copy and tag update."""
    if write_loc.numel() == 0:
        return
    keep = commit_mask.to(torch.bool)
    if not keep.any():
        return
    src_loc = write_loc[keep]
    pos_k = pos[keep].to(torch.int64)
    dst_loc = req[keep].to(torch.int64) * int(capacity) + pos_k % int(capacity)
    copy_request_window_rows(src, dst, src_loc, dst_loc)
    tags.index_copy_(0, dst_loc, pos_k.to(tags.dtype))
