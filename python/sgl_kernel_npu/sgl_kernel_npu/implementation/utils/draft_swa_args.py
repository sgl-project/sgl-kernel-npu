# SPDX-License-Identifier: Apache-2.0
"""Replay arguments and shared input validation for build_draft_swa_slots."""

from typing import NamedTuple

import torch

_INT_DTYPES = (torch.int32, torch.int64)


class DraftSWAReplay(NamedTuple):
    """Optional graph-replay tensors refreshed in the same launch."""

    positions: torch.Tensor
    final_seq_lens: torch.Tensor | None
    actual_seq_lengths_kv: torch.Tensor
    swa_loc: torch.Tensor
    cycle_state: torch.Tensor | None
    live_requests: int


def _check_1d_int_tensor(name, tensor, *, device, require_npu):
    if not isinstance(tensor, torch.Tensor):
        raise ValueError(f"{name} must be a torch.Tensor")
    if tensor.ndim != 1:
        raise ValueError(f"{name} must be 1D")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    if tensor.dtype not in _INT_DTYPES:
        raise ValueError(f"{name} must have dtype int32 or int64")
    if tensor.device != device:
        raise ValueError(f"{name} must be on the same device as seq_lens")
    if require_npu and tensor.device.type != "npu":
        raise ValueError(f"{name} must be on an NPU device")


def _check_replay_tensor(name, tensor, *, needed, device, require_npu):
    _check_1d_int_tensor(name, tensor, device=device, require_npu=require_npu)
    if int(tensor.numel()) < needed:
        raise ValueError(f"{name} must have at least {needed} elements")


def validate_draft_swa_inputs(
    seq_lens,
    req_pool_indices,
    valid_from,
    page_table,
    slots_out,
    lengths_out,
    *,
    window,
    draft_width,
    page_size,
    ring_size,
    replay,
    require_npu,
):
    """Validate metadata, shapes and devices without device synchronization."""
    if not isinstance(window, int) or window < 0:
        raise ValueError("window must be a nonnegative int")
    if not isinstance(draft_width, int) or draft_width <= 0:
        raise ValueError("draft_width must be a positive int")
    if not isinstance(page_size, int) or page_size <= 0:
        raise ValueError("page_size must be a positive int")
    if not isinstance(ring_size, int) or ring_size < 0:
        raise ValueError("ring_size must be a nonnegative int")

    if not isinstance(seq_lens, torch.Tensor):
        raise ValueError("seq_lens must be a torch.Tensor")
    device = seq_lens.device
    _check_1d_int_tensor("seq_lens", seq_lens, device=device, require_npu=require_npu)
    _check_1d_int_tensor(
        "req_pool_indices",
        req_pool_indices,
        device=device,
        require_npu=require_npu,
    )

    if not isinstance(slots_out, torch.Tensor) or not isinstance(
        lengths_out, torch.Tensor
    ):
        raise ValueError("slots_out and lengths_out must be torch.Tensor")
    if not isinstance(page_table, torch.Tensor):
        raise ValueError("page_table must be a torch.Tensor")
    if slots_out.ndim != 3 or slots_out.shape[1] != 1:
        raise ValueError("slots_out must have shape [queries, 1, sparse_width]")
    queries = int(slots_out.shape[0])
    if int(slots_out.shape[-1]) <= 0:
        raise ValueError("sparse_width must be positive")
    if lengths_out.ndim != 2 or tuple(lengths_out.shape) != (queries, 1):
        raise ValueError(f"lengths_out must have shape ({queries}, 1)")
    for name, tensor in (("slots_out", slots_out), ("lengths_out", lengths_out)):
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
        if tensor.dtype not in _INT_DTYPES:
            raise ValueError(f"{name} must have dtype int32 or int64")
        if tensor.device != device:
            raise ValueError(f"{name} must be on the same device as seq_lens")
        if require_npu and tensor.device.type != "npu":
            raise ValueError(f"{name} must be on an NPU device")

    if page_table.ndim != 2:
        raise ValueError("page_table must be 2D [rows, max_pages]")
    if int(page_table.shape[1]) > 0 and page_table.stride(1) != 1:
        raise ValueError("page_table columns must have stride 1")
    if page_table.dtype not in _INT_DTYPES:
        raise ValueError("page_table must have dtype int32 or int64")
    if page_table.device != device:
        raise ValueError("page_table must be on the same device as seq_lens")
    if require_npu and page_table.device.type != "npu":
        raise ValueError("page_table must be on an NPU device")

    if valid_from is not None:
        _check_1d_int_tensor(
            "valid_from", valid_from, device=device, require_npu=require_npu
        )

    num_requests = (queries + draft_width - 1) // draft_width
    if replay is None:
        needed = min(int(seq_lens.numel()), num_requests)
        if int(req_pool_indices.numel()) < needed:
            raise ValueError("req_pool_indices must cover the live requests")
        if ring_size == 0 and int(page_table.shape[0]) < needed:
            raise ValueError("page_table must cover the live requests")
        return

    if ring_size <= 0:
        raise ValueError("ring_size must be positive when replay is provided")
    if int(seq_lens.numel()) < num_requests:
        raise ValueError("seq_lens must cover the full graph bucket in replay")
    if int(req_pool_indices.numel()) < num_requests:
        raise ValueError("req_pool_indices must cover the full graph bucket in replay")
    for attr in (
        "positions",
        "final_seq_lens",
        "actual_seq_lengths_kv",
        "swa_loc",
        "cycle_state",
        "live_requests",
    ):
        if not hasattr(replay, attr):
            raise ValueError("replay must be a DraftSWAReplay")
    live_requests = replay.live_requests
    if not isinstance(live_requests, int) or live_requests < 0:
        raise ValueError("replay.live_requests must be a nonnegative int")
    if live_requests > num_requests:
        raise ValueError("replay.live_requests must not exceed the graph bucket size")
    _check_replay_tensor(
        "replay.positions",
        replay.positions,
        needed=queries,
        device=device,
        require_npu=require_npu,
    )
    _check_replay_tensor(
        "replay.swa_loc",
        replay.swa_loc,
        needed=queries,
        device=device,
        require_npu=require_npu,
    )
    _check_replay_tensor(
        "replay.actual_seq_lengths_kv",
        replay.actual_seq_lengths_kv,
        needed=num_requests,
        device=device,
        require_npu=require_npu,
    )
    if replay.final_seq_lens is not None:
        _check_replay_tensor(
            "replay.final_seq_lens",
            replay.final_seq_lens,
            needed=num_requests,
            device=device,
            require_npu=require_npu,
        )
    if replay.cycle_state is not None:
        _check_replay_tensor(
            "replay.cycle_state",
            replay.cycle_state,
            needed=num_requests,
            device=device,
            require_npu=require_npu,
        )


__all__ = ["DraftSWAReplay", "validate_draft_swa_inputs"]
