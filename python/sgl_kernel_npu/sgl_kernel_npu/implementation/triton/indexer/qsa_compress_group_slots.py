# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Adapted from the vLLM NPU plugin, qwen4_exp/qsa.py."""

import torch
import triton
import triton.language as tl
from sgl_kernel_npu.implementation.triton.utils.triton_utils import (
    get_device_properties,
)

# Each first_positions row has 3 int64 coordinates (24 bytes < 32B Ascend DMA
# block). Grouping 8 rows per chunk assigns each vector core an exact 192-byte
# (6 x 32B DMA block, 3 x 64B cache line) output slice so distinct cores never
# share a 32B/64B write boundary.
_CHUNK_ROWS = 8


@triton.jit(
    do_not_specialize=[
        "num_rows",
        "num_chunks",
        "KEY_ROW",
        "KEY_COL",
        "ROPE_ROW",
        "ROPE_COL",
        "GROUP_ROW",
        "GROUP_COL",
    ]
)
def _qsa_compress_group_slots(
    keys,
    rope,
    groups,
    pooled,
    first_positions,
    num_rows,
    num_chunks,
    KEY_ROW,
    KEY_COL,
    ROPE_ROW,
    ROPE_COL,
    GROUP_ROW,
    GROUP_COL,
    IS_KEY_COL_CONTIG: tl.constexpr,
    CHUNK_ROWS: tl.constexpr,
    POS_TILE: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_D: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    base_chunks = num_chunks // num_progs
    extra_chunks = num_chunks % num_progs
    start_chunk = pid * base_chunks + tl.where(pid < extra_chunks, pid, extra_chunks)
    chunk_count = base_chunks + tl.where(pid < extra_chunks, 1, 0)

    num_rows_i64 = tl.cast(num_rows, tl.int64)
    key_row_i64 = tl.cast(KEY_ROW, tl.int64)
    key_col_i64 = tl.cast(KEY_COL, tl.int64)
    rope_row_i64 = tl.cast(ROPE_ROW, tl.int64)
    rope_col_i64 = tl.cast(ROPE_COL, tl.int64)
    group_row_i64 = tl.cast(GROUP_ROW, tl.int64)
    group_col_i64 = tl.cast(GROUP_COL, tl.int64)

    dims = tl.arange(0, BLOCK_D)
    key_col_offsets = dims if IS_KEY_COL_CONTIG else dims * key_col_i64
    pos_idx = tl.arange(0, POS_TILE)
    pos_row_grp_offs = tl.cast(pos_idx // 3, tl.int64) * group_row_i64
    pos_axis_offs = tl.cast(pos_idx % 3, tl.int64) * rope_col_i64
    inv_ratio: tl.constexpr = 1.0 / COMPRESS_RATIO

    for chunk in range(start_chunk, start_chunk + chunk_count):
        base_row_i64 = tl.cast(chunk, tl.int64) * CHUNK_ROWS
        rem_rows = tl.cast(
            tl.minimum(num_rows_i64 - base_row_i64, CHUNK_ROWS), tl.int32
        )

        # Write up to CHUNK_ROWS rows (24 int64 = 192B = 6 x 32B = 3 x 64B for
        # CHUNK_ROWS=8) in one 64B-aligned contiguous store with a strict
        # one-sided prefix mask so adjacent cores never share a 32B/64B block.
        valid_pos = pos_idx < rem_rows * 3
        safe_grp_offs = tl.where(valid_pos, pos_row_grp_offs, 0)
        grp_chunk_base = base_row_i64 * group_row_i64
        first_slots = tl.load(
            groups + grp_chunk_base + safe_grp_offs,
            mask=valid_pos,
            other=0,
        ).to(tl.int64)
        pos_vals = tl.load(
            rope + first_slots * rope_row_i64 + pos_axis_offs,
            mask=valid_pos,
            other=0,
        )
        tl.store(
            first_positions + base_row_i64 * 3 + pos_idx,
            pos_vals,
            mask=valid_pos,
        )

        # Groups can refer to nonadjacent slots in the key cache.
        for r_local in range(rem_rows):
            row_i64 = base_row_i64 + r_local
            grp_base = row_i64 * group_row_i64
            accumulator = tl.zeros((BLOCK_D,), dtype=tl.float32)
            for offset in tl.static_range(0, COMPRESS_RATIO):
                slot = tl.load(groups + grp_base + offset * group_col_i64).to(tl.int64)
                key_ptr = keys + slot * key_row_i64 + key_col_offsets
                if WIDTH == BLOCK_D:
                    values = tl.load(key_ptr).to(tl.float32)
                else:
                    values = tl.load(key_ptr, mask=dims < WIDTH, other=0.0).to(
                        tl.float32
                    )
                accumulator += values
            mean_val = (accumulator * inv_ratio).to(tl.bfloat16)
            if WIDTH == BLOCK_D:
                tl.store(pooled + row_i64 * WIDTH + dims, mean_val)
            else:
                tl.store(pooled + row_i64 * WIDTH + dims, mean_val, mask=dims < WIDTH)


def qsa_compress_group_slots(keys, positions, groups):
    if keys.ndim == 3:
        if keys.shape[1] != 1:
            raise ValueError("keys must have one head")
        keys = keys[:, 0]
    if keys.ndim != 2 or keys.dtype != torch.bfloat16 or keys.shape[1] != 128:
        raise ValueError("keys must have BF16 rows of width 128")
    if positions.shape != (keys.shape[0], 3) or positions.dtype != torch.int64:
        raise ValueError("positions must be int64 [slots, 3]")
    if (
        groups.ndim != 2
        or groups.shape[1] != 4
        or groups.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("groups must be integer [rows, 4]")
    if keys.device != positions.device or keys.device != groups.device:
        raise ValueError("keys, positions and groups must share a device")
    num_rows = groups.shape[0]
    if num_rows and keys.shape[0] == 0:
        raise ValueError("keys must be non-empty when groups is non-empty")
    pooled = torch.empty(
        (num_rows, 1, keys.shape[1]), dtype=keys.dtype, device=keys.device
    )
    first = torch.empty((num_rows, 3), dtype=positions.dtype, device=positions.device)
    if num_rows:
        _, num_vectorcore = get_device_properties()
        num_chunks = triton.cdiv(num_rows, _CHUNK_ROWS)
        cores = min(num_chunks, num_vectorcore)
        _qsa_compress_group_slots[(cores,)](
            keys,
            positions,
            groups,
            pooled,
            first,
            num_rows,
            num_chunks,
            KEY_ROW=keys.stride(0),
            KEY_COL=keys.stride(1),
            ROPE_ROW=positions.stride(0),
            ROPE_COL=positions.stride(1),
            GROUP_ROW=groups.stride(0),
            GROUP_COL=groups.stride(1),
            IS_KEY_COL_CONTIG=keys.stride(1) == 1,
            CHUNK_ROWS=_CHUNK_ROWS,
            POS_TILE=triton.next_power_of_2(_CHUNK_ROWS * 3),
            WIDTH=128,
            BLOCK_D=128,
            COMPRESS_RATIO=4,
        )
    return pooled, first
