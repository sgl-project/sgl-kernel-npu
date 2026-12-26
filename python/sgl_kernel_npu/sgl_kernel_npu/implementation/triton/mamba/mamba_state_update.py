"""
Complete the following functions:
    Fully fused gather-scatter with built-in masking for mamba state updates.

    This function fuses the following operations into a single kernel:
    1. valid_mask = step_indices_raw >= 0
    2. valid_indices = valid_mask.nonzero()
    3. dst_indices = dst_indices_raw[valid_indices]  (index_select)
    4. step_indices = step_indices_raw[valid_indices]  (index_select)
    5. for each valid i: dst[:, dst_indices[i], :] = src[:, i, step_indices[i], :]

follow gpu kernel: https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/attention/mamba/mamba_state_scatter_triton.py
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from sgl_kernel_npu.utils.triton_utils import get_device_properties


def _compute_flat_copy_block_size(total_elems: int, elem_size: int) -> int:
    """Compute a 1D power-of-2 block size that fits comfortably inside Ascend UB.

    Caps the single-buffer payload at <= 16 KiB and <= 8192 elements so that
    double-buffered payload + 1D int32 offsets + 1D mask stay <= 72 KiB
    (< 40% of the 192 KiB Ascend 910B/910C AIV Unified Buffer) for any
    (H, V, K) shape and dtype.
    """
    max_elems = min(8192, max(256, 16384 // max(1, elem_size)))
    max_elems = 1 << (max_elems.bit_length() - 1)
    return min(max_elems, triton.next_power_of_2(max(32, total_elems)))


def _compute_kda_block_sizes(v_dim: int, k_dim: int, elem_size: int) -> tuple[int, int]:
    """Compute 2D (BLOCK_V, BLOCK_K) tile sizes bounded within Ascend UB.

    Caps the 2D tile at <= 16 KiB payload and <= 4096 elements so that
    double-buffered payload + 2D src/dst offset tensors + in-UB transpose
    scratchpad + 2D mask stay well below the 192 KiB Ascend AIV Unified
    Buffer for any (V, K) and dtype. For 128x128 states this selects a
    symmetric (64, 64) tile (256B FP32 / 128B BF16 contiguous bursts on
    both source K and transposed destination V).
    """
    max_elems = min(4096, max(256, 16384 // max(1, elem_size)))
    max_elems = 1 << (max_elems.bit_length() - 1)
    v_pow2 = triton.next_power_of_2(max(16, v_dim))
    k_pow2 = triton.next_power_of_2(max(16, k_dim))
    block_v = min(64, max_elems, v_pow2)
    block_k = min(128, max(1, max_elems // block_v), k_pow2)
    return block_v, block_k


@triton.jit(
    do_not_specialize=[
        "layer_stride",
        "size_stride",
        "draft_stride",
        "dst_layer_stride",
        "dst_size_stride",
        "total_elems",
        "num_layers",
    ]
)
def move_cache_dynamic_last_kernel_h_block(
    dst_cache_ptr,
    src_cache_ptr,
    dst_indices_ptr,
    src_indices_ptr,
    last_steps_ptr,
    layer_stride,
    size_stride,
    draft_stride,
    dst_layer_stride,
    dst_size_stride,
    total_elems,
    num_layers,
    BLOCK_SIZE: tl.constexpr,
):
    valid_id = tl.program_id(0)

    # Load actual indices
    dst_idx_val = tl.load(dst_indices_ptr + valid_id).to(tl.int64)
    src_idx_val = tl.load(src_indices_ptr + valid_id).to(tl.int64)
    last_step_val = tl.load(last_steps_ptr + valid_id).to(tl.int64)
    if last_step_val < 0:
        return

    layer_stride_i64 = tl.cast(layer_stride, tl.int64)
    size_stride_i64 = tl.cast(size_stride, tl.int64)
    draft_stride_i64 = tl.cast(draft_stride, tl.int64)
    dst_layer_stride_i64 = tl.cast(dst_layer_stride, tl.int64)
    dst_size_stride_i64 = tl.cast(dst_size_stride, tl.int64)
    offs = tl.arange(0, BLOCK_SIZE)

    # Read the layer stride from the grid to avoid specializing on the batch size.
    for l in range(tl.program_id(1), num_layers, tl.num_programs(1)):
        l_i64 = tl.cast(l, tl.int64)
        src_addr = (
            src_cache_ptr
            + l_i64 * layer_stride_i64
            + src_idx_val * size_stride_i64
            + last_step_val * draft_stride_i64
        )
        dst_base_addr = (
            dst_cache_ptr
            + l_i64 * dst_layer_stride_i64
            + dst_idx_val * dst_size_stride_i64
        )

        # Copy the physically contiguous H * V * K state slice in UB-safe 1D chunks.
        for off0 in range(0, total_elems, BLOCK_SIZE):
            idx = off0 + offs
            mask = idx < total_elems
            src_block = tl.load(src_addr + idx, mask=mask)
            tl.store(dst_base_addr + idx, src_block, mask=mask)


def move_intermediate_cache(
    ssm_states,
    intermediate_state_cache,
    dst_indices_tensor,
    src_indices_tensor,
    last_steps_tensor,
    h_block_size=2,
):
    """
    Move intermediate cache to SSM states using Triton kernel.

    Args:
        ssm_states: Destination SSM states tensor
        intermediate_state_cache: Source intermediate state cache
        dst_indices_tensor: Valid destination indices tensor
        src_indices_tensor: Valid source indices tensor
        last_steps_tensor: Last steps tensor
        h_block_size: Retained for backward API compatibility; chunk sizing is
            computed automatically from dtype and state extent to stay within UB.
    """
    del h_block_size
    L, S, D, H, V, K = intermediate_state_cache.shape

    strides = intermediate_state_cache.stride()
    layer_stride, size_stride, draft_stride = (
        int(strides[0]),
        int(strides[1]),
        int(strides[2]),
    )
    dst_layer_stride, dst_size_stride = int(ssm_states.stride()[0]), int(
        ssm_states.stride()[1]
    )
    assert len(dst_indices_tensor) == len(
        last_steps_tensor
    ), "Destination indices lengths must match"
    assert len(src_indices_tensor) == len(
        last_steps_tensor
    ), "Source indices lengths must match"

    num_requests = len(dst_indices_tensor)
    total_elems = H * V * K
    if num_requests == 0 or L == 0 or total_elems == 0:
        return ssm_states

    if not dst_indices_tensor.is_contiguous():
        dst_indices_tensor = dst_indices_tensor.contiguous()
    if not src_indices_tensor.is_contiguous():
        src_indices_tensor = src_indices_tensor.contiguous()
    if not last_steps_tensor.is_contiguous():
        last_steps_tensor = last_steps_tensor.contiguous()

    elem_size = max(ssm_states.element_size(), intermediate_state_cache.element_size())
    block_size = _compute_flat_copy_block_size(total_elems, elem_size)

    # Split the layer loop only when spare vector cores can cover another
    # program for every request. Large batches keep one program per request.
    _, vector_cores = get_device_properties()
    layer_splits = min(L, max(1, vector_cores // num_requests))
    grid = (num_requests, layer_splits)

    move_cache_dynamic_last_kernel_h_block[grid](
        dst_cache_ptr=ssm_states,
        src_cache_ptr=intermediate_state_cache,
        dst_indices_ptr=dst_indices_tensor,
        src_indices_ptr=src_indices_tensor,
        last_steps_ptr=last_steps_tensor,
        layer_stride=layer_stride,
        size_stride=size_stride,
        draft_stride=draft_stride,
        dst_layer_stride=dst_layer_stride,
        dst_size_stride=dst_size_stride,
        total_elems=total_elems,
        num_layers=L,
        BLOCK_SIZE=block_size,
    )

    return ssm_states


@triton.jit(
    do_not_specialize=[
        "layer_stride",
        "size_stride",
        "draft_stride",
        "dst_layer_stride",
        "dst_size_stride",
        "dst_h_stride",
        "h_dim",
        "dim_v",
    ]
)
def move_cache_dynamic_last_kernel_h_block_kda(
    dst_cache_ptr,
    src_cache_ptr,
    dst_indices_ptr,
    src_indices_ptr,
    last_steps_ptr,
    layer_stride,
    size_stride,
    draft_stride,
    dst_layer_stride,
    dst_size_stride,
    dst_h_stride,
    dst_v_stride,
    dst_k_stride,
    h_dim,
    dim_v,
    dim_k,
    BLOCK_V: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """KDA-specific mover that respects non-contiguous destination strides.

    On NPU the temporal state (dst) is transposed (-1, -2), so its
    (H, V, K) layout differs from the source. This kernel indexes the
    destination through its real per-element strides and tiles both dim_v
    and dim_k into UB-bounded 2D chunks per head.
    """
    valid_id = tl.program_id(0)
    pid_layer = tl.program_id(1)

    dst_idx_val = tl.load(dst_indices_ptr + valid_id).to(tl.int64)
    src_idx_val = tl.load(src_indices_ptr + valid_id).to(tl.int64)
    last_step_val = tl.load(last_steps_ptr + valid_id).to(tl.int64)
    if last_step_val < 0:
        return

    pid_layer_i64 = tl.cast(pid_layer, tl.int64)
    src_addr = (
        src_cache_ptr
        + pid_layer_i64 * tl.cast(layer_stride, tl.int64)
        + src_idx_val * tl.cast(size_stride, tl.int64)
        + last_step_val * tl.cast(draft_stride, tl.int64)
    )
    dst_base_addr = (
        dst_cache_ptr
        + pid_layer_i64 * tl.cast(dst_layer_stride, tl.int64)
        + dst_idx_val * tl.cast(dst_size_stride, tl.int64)
    )
    src_h_stride = tl.cast(dim_v, tl.int64) * tl.cast(dim_k, tl.int64)
    dst_h_stride_i64 = tl.cast(dst_h_stride, tl.int64)
    v_range = tl.arange(0, BLOCK_V)
    k_range = tl.arange(0, BLOCK_K)

    for h in range(0, h_dim):
        h_i64 = tl.cast(h, tl.int64)
        src_h_addr = src_addr + h_i64 * src_h_stride
        dst_h_addr = dst_base_addr + h_i64 * dst_h_stride_i64

        for v_start in range(0, dim_v, BLOCK_V):
            v_offsets = v_start + v_range
            v_mask = v_offsets < dim_v

            for k_start in range(0, dim_k, BLOCK_K):
                k_offsets = k_start + k_range
                k_mask = k_offsets < dim_k

                mask = v_mask[:, None] & k_mask[None, :]

                # src is contiguous in (H, V, K) -> flat offset within head.
                src_linear_offset = v_offsets[:, None] * dim_k + k_offsets[None, :]
                # dst uses its real per-element strides within head.
                dst_linear_offset = (
                    v_offsets[:, None] * dst_v_stride
                    + k_offsets[None, :] * dst_k_stride
                )

                src_block = tl.load(src_h_addr + src_linear_offset, mask=mask)
                tl.store(dst_h_addr + dst_linear_offset, src_block, mask=mask)


def move_intermediate_cache_kda(
    ssm_states,
    intermediate_state_cache,
    dst_indices_tensor,
    src_indices_tensor,
    last_steps_tensor,
    h_block_size=1,
):
    """Move intermediate cache to SSM states (KDA-transposed-dst aware).

    Compared with ``move_intermediate_cache``, this variant preserves the
    destination (H, V, K) per-element strides and tiles both dim_v and
    dim_k into UB-bounded 2D chunks. Required when the SSM temporal state
    is not contiguous in the (V, K) plane -- e.g. Kimi-K3 on Ascend where
    the cache is transposed (-1, -2).
    """
    del h_block_size
    L, S, D, H, V, K = intermediate_state_cache.shape

    strides = intermediate_state_cache.stride()
    layer_stride, size_stride, draft_stride = (
        int(strides[0]),
        int(strides[1]),
        int(strides[2]),
    )
    dst_strides = ssm_states.stride()
    dst_layer_stride, dst_size_stride = int(dst_strides[0]), int(dst_strides[1])
    dst_h_stride, dst_v_stride, dst_k_stride = (
        int(dst_strides[2]),
        int(dst_strides[3]),
        int(dst_strides[4]),
    )
    assert len(dst_indices_tensor) == len(
        last_steps_tensor
    ), "Destination indices lengths must match"
    assert len(src_indices_tensor) == len(
        last_steps_tensor
    ), "Source indices lengths must match"

    num_requests = len(dst_indices_tensor)
    if num_requests == 0 or L == 0 or H == 0 or V == 0 or K == 0:
        return ssm_states

    if not dst_indices_tensor.is_contiguous():
        dst_indices_tensor = dst_indices_tensor.contiguous()
    if not src_indices_tensor.is_contiguous():
        src_indices_tensor = src_indices_tensor.contiguous()
    if not last_steps_tensor.is_contiguous():
        last_steps_tensor = last_steps_tensor.contiguous()

    elem_size = max(ssm_states.element_size(), intermediate_state_cache.element_size())
    block_v, block_k = _compute_kda_block_sizes(V, K, elem_size)

    # Each program copies one request's state for one layer.
    grid = (num_requests, L)

    move_cache_dynamic_last_kernel_h_block_kda[grid](
        dst_cache_ptr=ssm_states,
        src_cache_ptr=intermediate_state_cache,
        dst_indices_ptr=dst_indices_tensor,
        src_indices_ptr=src_indices_tensor,
        last_steps_ptr=last_steps_tensor,
        layer_stride=layer_stride,
        size_stride=size_stride,
        draft_stride=draft_stride,
        dst_layer_stride=dst_layer_stride,
        dst_size_stride=dst_size_stride,
        dst_h_stride=dst_h_stride,
        dst_v_stride=dst_v_stride,
        dst_k_stride=dst_k_stride,
        h_dim=H,
        dim_v=V,
        dim_k=K,
        BLOCK_V=block_v,
        BLOCK_K=block_k,
    )

    return ssm_states


@triton.jit
def _conv_state_rollback_kernel(
    conv_states_ptr,
    state_indices_ptr,
    step_indices_ptr,
    draft_token_num,
    num_dims: tl.constexpr,
    conv_window_size: tl.constexpr,
    layer_stride,
    req_stride,
    window_stride,
    dim_stride,
    active_tail: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Strided Triton kernel for rolling back conv states after speculative verification."""
    pid_req = tl.program_id(0)
    pid_layer = tl.program_id(1)

    state_idx = tl.load(state_indices_ptr + pid_req).to(tl.int64)
    step_idx = tl.load(step_indices_ptr + pid_req).to(tl.int64)

    if state_idx < 0 or step_idx < 0:
        return

    shift = (draft_token_num - 1) - step_idx
    if shift <= 0 or shift >= conv_window_size:
        return

    base_offset = state_idx * tl.cast(req_stride, tl.int64) + tl.cast(
        pid_layer, tl.int64
    ) * tl.cast(layer_stride, tl.int64)
    win_stride_i64 = tl.cast(window_stride, tl.int64)
    dim_stride_i64 = tl.cast(dim_stride, tl.int64)
    offs_d = tl.arange(0, BLOCK_D)

    max_src = conv_window_size - shift
    if active_tail > 0:
        start_src = tl.maximum(max_src - active_tail, tl.cast(0, tl.int64))
    else:
        start_src = tl.cast(0, tl.int64)
    n_rows = (max_src - start_src).to(tl.int32)

    for d0 in range(0, num_dims, BLOCK_D):
        d_idx = d0 + offs_d
        d_mask = d_idx < num_dims
        d_off = d_idx.to(tl.int64) * dim_stride_i64
        for step_back in range(0, n_rows):
            window_idx = max_src - 1 - step_back
            src_ptr = (
                conv_states_ptr + base_offset + window_idx * win_stride_i64 + d_off
            )
            dst_ptr = (
                conv_states_ptr
                + base_offset
                + (window_idx + shift) * win_stride_i64
                + d_off
            )
            data = tl.load(src_ptr, mask=d_mask)
            tl.store(dst_ptr, data, mask=d_mask)


@triton.jit(
    do_not_specialize=[
        "B",
        "NUM_LAYERS",
        "DRAFT_NUM",
        "layer_stride",
        "slot_stride",
        "win_stride",
    ]
)
def _conv_state_rollback_persistent_kernel(
    CONV_ptr,
    STATE_IDX_ptr,
    STEP_IDX_ptr,
    B,
    NUM_LAYERS,
    DRAFT_NUM,
    layer_stride,
    slot_stride,
    win_stride,
    WIN_LEN: tl.constexpr,
    NUM_DIMS: tl.constexpr,
    ACTIVE_TAIL: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Persistent 56-AIV tiled rollback for contiguous 4D conv_states.

    Supports both full-window rollback (ACTIVE_TAIL == 0) and active-tail-only
    rollback (e.g. ACTIVE_TAIL == 3 for kernel_size=4 depthwise causal conv1d).
    """
    pid = tl.program_id(0)
    n_progs = tl.num_programs(0)
    n_d = (NUM_DIMS + BLOCK_D - 1) // BLOCK_D
    total_tasks = NUM_LAYERS * B * n_d
    offs_d = tl.arange(0, BLOCK_D)

    for task in range(pid, total_tasks, n_progs):
        i_l = task // (B * n_d)
        rem = task - i_l * (B * n_d)
        i_b = rem // n_d
        i_d = rem - i_b * n_d

        step_idx = tl.load(STEP_IDX_ptr + i_b).to(tl.int64)
        shift = (DRAFT_NUM - 1) - step_idx
        if (step_idx >= 0) & (shift > 0) & (shift < WIN_LEN):
            slot = tl.load(STATE_IDX_ptr + i_b).to(tl.int64)
            if slot >= 0:
                d_idx = i_d * BLOCK_D + offs_d
                d_mask = d_idx < NUM_DIMS
                base = (
                    tl.cast(i_l, tl.int64) * layer_stride
                    + slot * slot_stride
                    + d_idx.to(tl.int64)
                )
                max_src = WIN_LEN - shift
                if ACTIVE_TAIL == 3 and max_src >= 3:
                    src0 = max_src - 3
                    r0 = tl.load(CONV_ptr + base + src0 * win_stride, mask=d_mask)
                    r1 = tl.load(CONV_ptr + base + (src0 + 1) * win_stride, mask=d_mask)
                    r2 = tl.load(CONV_ptr + base + (src0 + 2) * win_stride, mask=d_mask)
                    tl.store(
                        CONV_ptr + base + (WIN_LEN - 3) * win_stride, r0, mask=d_mask
                    )
                    tl.store(
                        CONV_ptr + base + (WIN_LEN - 2) * win_stride, r1, mask=d_mask
                    )
                    tl.store(
                        CONV_ptr + base + (WIN_LEN - 1) * win_stride, r2, mask=d_mask
                    )
                else:
                    if ACTIVE_TAIL > 0:
                        start_src = tl.maximum(
                            max_src - ACTIVE_TAIL, tl.cast(0, tl.int64)
                        )
                    else:
                        start_src = tl.cast(0, tl.int64)
                    n_rows = (max_src - start_src).to(tl.int32)
                    for step_back in range(0, n_rows):
                        src_row = max_src - 1 - step_back
                        val = tl.load(
                            CONV_ptr + base + src_row * win_stride, mask=d_mask
                        )
                        tl.store(
                            CONV_ptr + base + (src_row + shift) * win_stride,
                            val,
                            mask=d_mask,
                        )


def conv_state_rollback(
    conv_states: torch.Tensor,  # [num_layers, pool_size, conv_window_size, num_dims]
    state_indices: torch.Tensor,  # [num_requests]
    step_indices: torch.Tensor,  # [num_requests]
    draft_token_num: int,
    active_tail: int | None = None,
):
    """Roll back conv states after speculative verification using Triton kernel.

    Args:
        conv_states: Conv states tensor [num_layers, pool_size, conv_window_size, num_dims]
        state_indices: State indices for each request [num_requests]
        step_indices: Accepted steps for each request [num_requests]
        draft_token_num: Number of draft tokens
        active_tail: Optional number of trailing active window rows to restore
            (e.g. ``conv_kernel_size - 1 == 3``). ``None`` rolls back the full window.
    """
    num_requests = state_indices.shape[0]
    if num_requests == 0:
        return None

    if conv_states.ndim != 4:
        raise ValueError(f"conv_states must be 4D, got {conv_states.ndim}D")
    if state_indices.ndim != 1 or step_indices.ndim != 1:
        raise ValueError("state_indices and step_indices must be 1D")
    if state_indices.shape[0] != step_indices.shape[0]:
        raise ValueError("state_indices and step_indices must have the same length")
    if active_tail is not None and (
        isinstance(active_tail, bool)
        or not isinstance(active_tail, int)
        or active_tail < 1
    ):
        raise ValueError(
            f"active_tail must be a positive int or None, got {active_tail!r}"
        )

    num_layers = conv_states.shape[0]
    conv_window_size = conv_states.shape[2]
    num_dims = conv_states.shape[3]
    if num_layers == 0 or conv_states.numel() == 0:
        return conv_states
    tail_val = 0 if active_tail is None else min(active_tail, conv_window_size)

    state_indices = state_indices.to(torch.int32).contiguous()
    step_indices = step_indices.to(torch.int32).contiguous()

    if conv_states.is_contiguous():
        max_block_d = 4096 if conv_states.element_size() >= 4 else 8192
        block_d = min(max_block_d, triton.next_power_of_2(max(1, num_dims)))
        n_d = (num_dims + block_d - 1) // block_d
        _, num_vectorcore = get_device_properties()
        grid = (min(num_vectorcore, num_layers * num_requests * n_d),)
        _conv_state_rollback_persistent_kernel[grid](
            conv_states,
            state_indices,
            step_indices,
            num_requests,
            num_layers,
            draft_token_num,
            conv_states.stride(0),
            conv_states.stride(1),
            conv_states.stride(2),
            WIN_LEN=conv_window_size,
            NUM_DIMS=num_dims,
            ACTIVE_TAIL=tail_val,
            BLOCK_D=block_d,
        )
        return conv_states

    block_d = min(4096, triton.next_power_of_2(max(1, num_dims)))
    grid = (num_requests, num_layers)
    _conv_state_rollback_kernel[grid](
        conv_states,
        state_indices,
        step_indices,
        draft_token_num,
        num_dims,
        conv_window_size,
        conv_states.stride(0),
        conv_states.stride(1),
        conv_states.stride(2),
        conv_states.stride(3),
        active_tail=tail_val,
        BLOCK_D=block_d,
    )

    return conv_states


@triton.jit(
    do_not_specialize=["NUM_LAYERS", "B", "ROW_ELEMS", "layer_stride", "slot_stride"]
)
def _copy_tracked_conv_states_kernel(
    CONV_ptr,
    SRC_SLOTS_ptr,
    DST_SLOTS_ptr,
    TRACK_STEPS_ptr,
    NUM_LAYERS,
    B,
    ROW_ELEMS,
    layer_stride,
    slot_stride,
    BLOCK_E: tl.constexpr,
):
    """Persistent 56-AIV cross-layer conv_state snapshot copy for tracked rows only."""
    pid = tl.program_id(0)
    n_progs = tl.num_programs(0)
    total_tasks = NUM_LAYERS * B
    offs = tl.arange(0, BLOCK_E)

    for task in range(pid, total_tasks, n_progs):
        i_l = task // B
        i_b = task - i_l * B
        step = tl.load(TRACK_STEPS_ptr + i_b).to(tl.int64)
        if step >= 0:
            src = tl.load(SRC_SLOTS_ptr + i_b).to(tl.int64)
            dst = tl.load(DST_SLOTS_ptr + i_b).to(tl.int64)
            if (src >= 0) & (dst >= 0) & (src != dst):
                base = tl.cast(i_l, tl.int64) * layer_stride
                src_base = base + src * slot_stride
                dst_base = base + dst * slot_stride
                for off0 in range(0, ROW_ELEMS, BLOCK_E):
                    idx = off0 + offs
                    mask = idx < ROW_ELEMS
                    val = tl.load(CONV_ptr + src_base + idx, mask=mask)
                    tl.store(CONV_ptr + dst_base + idx, val, mask=mask)


def copy_tracked_conv_states(
    conv_states: torch.Tensor,
    src_slots: torch.Tensor,
    dst_slots: torch.Tensor,
    track_steps: torch.Tensor,
) -> torch.Tensor:
    """Copy ``conv_states[:, src_slots[b]]`` to ``conv_states[:, dst_slots[b]]`` where ``track_steps[b] >= 0``.

    Skips rows with ``track_steps[b] < 0``, negative slot indices, or ``src == dst``,
    avoiding full-batch self-copy overhead across all layers during speculative Radix tracking.
    """
    if conv_states.ndim < 2:
        raise ValueError(f"conv_states must be at least 2D, got {conv_states.ndim}D")
    if src_slots.ndim != 1 or dst_slots.ndim != 1 or track_steps.ndim != 1:
        raise ValueError("src_slots, dst_slots, and track_steps must be 1D")
    B = dst_slots.shape[0]
    if src_slots.shape[0] != B or track_steps.shape[0] != B:
        raise ValueError("src_slots, dst_slots, and track_steps must have equal length")
    if B == 0 or conv_states.numel() == 0:
        return conv_states
    if not conv_states.is_contiguous():
        valid = (
            (track_steps >= 0)
            & (src_slots >= 0)
            & (dst_slots >= 0)
            & (src_slots != dst_slots)
        )
        if valid.any():
            src_v = src_slots[valid].to(torch.int64)
            dst_v = dst_slots[valid].to(torch.int64)
            conv_states[:, dst_v] = conv_states[:, src_v].clone()
        return conv_states

    num_layers = conv_states.shape[0]
    row_elems = conv_states.stride(1)
    src_c = src_slots.contiguous()
    dst_c = dst_slots.contiguous()
    steps_c = track_steps.contiguous()
    _, num_vectorcore = get_device_properties()
    grid = (min(num_vectorcore, num_layers * B),)
    _copy_tracked_conv_states_kernel[grid](
        conv_states,
        src_c,
        dst_c,
        steps_c,
        num_layers,
        B,
        row_elems,
        conv_states.stride(0),
        conv_states.stride(1),
        BLOCK_E=4096,
    )
    return conv_states
