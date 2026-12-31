"""Triton implementation of scatter_final_ssm_state."""

import torch
import triton
import triton.language as tl

from ..utils.triton_utils import get_device_properties

# Tiling and UB budget constants (sized for arch22's 192 KiB UB per AIV).
# Contiguous loop: 8192 elems = 32 KiB FP32 + 16 KiB BF16 = 48 KiB/stage,
# leaving ample room for double-buffered num_stages=2.
_CONTIG_LOOP_BLOCK_ELEM = 8192
# Contiguous small-batch split: 16384 elems = 64 KiB FP32 + 32 KiB BF16 = 96 KiB
# single-stage tile to improve core utilization when N is small.
_CONTIG_SPLIT_BLOCK_ELEM = 16384
# Transposed full-head tl.trans path: cap at 128x128 elems / 64 KiB FP32 source
# tile so cast-before-transpose stays within UB without spilling.
_TRANS_MAX_FULL_TILE_ELEMS = 128 * 128
_TRANS_MAX_FULL_TILE_BYTES = 128 * 128 * 4
# Small-batch transposed K-split: split K into 64-wide chunks when K >= 128 to
# double active cores while preserving full dim_v contiguous MTE3 row width.
_TRANS_KSPLIT_BLOCK_K = 64
_TRANS_KSPLIT_MIN_K = 128
# Enable num_stages=2 on transposed persistent loop only when src+dst tile
# bytes fit in half of 192 KiB UB (96 KiB = 98304 B), keeping FP32->FP32 single-stage.
_TRANS_MULTISTAGE_MAX_BYTES = 98304
# Generic strided fallback: 32 x 64 = 2048 elems. Non-unit strided int64
# loads/stores materialize extra temporaries in BiShengIR (32 x 128 overflowed
# 192 KiB UB on arch22 at 256 KiB).
_GENERIC_BLOCK_V = 32
_GENERIC_MAX_BLOCK_K = 64


@triton.jit
def _scatter_final_ssm_state_contig_1d_kernel(
    dst_ptr,
    src_ptr,
    source_indices_ptr,
    dst_slot_stride,
    src_seq_stride,
    idx_stride,
    unit_numel,
    BLOCK_ELEM: tl.constexpr,
    EVEN: tl.constexpr,
):
    seq_id = tl.program_id(0)
    blk_id = tl.program_id(1)

    slot_idx = tl.cast(tl.load(source_indices_ptr + seq_id * idx_stride), tl.int64)
    if slot_idx < 0:
        return

    src_base = src_ptr + tl.cast(seq_id, tl.int64) * tl.cast(src_seq_stride, tl.int64)
    dst_base = dst_ptr + slot_idx * tl.cast(dst_slot_stride, tl.int64)
    offsets = blk_id * BLOCK_ELEM + tl.arange(0, BLOCK_ELEM)
    dst_dtype = dst_ptr.dtype.element_ty
    if EVEN:
        tile = tl.load(src_base + offsets)
        tl.store(dst_base + offsets, tile.to(dst_dtype))
    else:
        mask = offsets < unit_numel
        tile = tl.load(src_base + offsets, mask=mask, other=0)
        tl.store(dst_base + offsets, tile.to(dst_dtype), mask=mask)


@triton.jit
def _scatter_final_ssm_state_contig_loop_kernel(
    dst_ptr,
    src_ptr,
    source_indices_ptr,
    dst_slot_stride,
    src_seq_stride,
    idx_stride,
    unit_numel,
    BLOCK_ELEM: tl.constexpr,
    EVEN: tl.constexpr,
):
    seq_id = tl.program_id(0)

    slot_idx = tl.cast(tl.load(source_indices_ptr + seq_id * idx_stride), tl.int64)
    if slot_idx < 0:
        return

    src_base = src_ptr + tl.cast(seq_id, tl.int64) * tl.cast(src_seq_stride, tl.int64)
    dst_base = dst_ptr + slot_idx * tl.cast(dst_slot_stride, tl.int64)
    dst_dtype = dst_ptr.dtype.element_ty
    for start in range(0, unit_numel, BLOCK_ELEM):
        offsets = start + tl.arange(0, BLOCK_ELEM)
        if EVEN:
            tile = tl.load(src_base + offsets)
            tl.store(dst_base + offsets, tile.to(dst_dtype))
        else:
            mask = offsets < unit_numel
            tile = tl.load(src_base + offsets, mask=mask, other=0)
            tl.store(dst_base + offsets, tile.to(dst_dtype), mask=mask)


@triton.jit
def _scatter_final_ssm_state_trans_pers_kernel(
    dst_ptr,
    src_ptr,
    source_indices_ptr,
    dst_slot_stride,
    dst_h_stride,
    dst_k_stride,
    src_seq_stride,
    src_h_stride,
    src_v_stride,
    idx_stride,
    dim_v,
    dim_k,
    num_heads: tl.constexpr,
    total_tasks,
    BLOCK_V: tl.constexpr,
    BLOCK_K: tl.constexpr,
    EVEN_V: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    """Copy [N, H, V, K] into transposed dst (dst_v_stride == 1).

    Casts before ``tl.trans`` in UB so both MTE2 loads and MTE3 stores are
    unit-stride contiguous while halving transpose traffic for fp32 -> bf16/fp16.
    """
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    v_off = tl.arange(0, BLOCK_V)
    k_off = tl.arange(0, BLOCK_K)
    dst_dtype = dst_ptr.dtype.element_ty
    sv = tl.cast(src_v_stride, tl.int64)
    dk = tl.cast(dst_k_stride, tl.int64)

    for task_id in range(pid, total_tasks, num_pids):
        head_id = task_id % num_heads
        seq_id = task_id // num_heads
        slot_idx = tl.cast(tl.load(source_indices_ptr + seq_id * idx_stride), tl.int64)
        if slot_idx >= 0:
            src_base = (
                src_ptr
                + tl.cast(seq_id, tl.int64) * tl.cast(src_seq_stride, tl.int64)
                + tl.cast(head_id, tl.int64) * tl.cast(src_h_stride, tl.int64)
            )
            dst_base = (
                dst_ptr
                + slot_idx * tl.cast(dst_slot_stride, tl.int64)
                + tl.cast(head_id, tl.int64) * tl.cast(dst_h_stride, tl.int64)
            )
            if EVEN_V and EVEN_K:
                src_tile = tl.load(src_base + v_off[:, None] * sv + k_off[None, :])
                dst_tile = tl.trans(src_tile.to(dst_dtype))
                tl.store(dst_base + k_off[:, None] * dk + v_off[None, :], dst_tile)
            else:
                v_mask = v_off < dim_v
                k_mask = k_off < dim_k
                src_tile = tl.load(
                    src_base + v_off[:, None] * sv + k_off[None, :],
                    mask=v_mask[:, None] & k_mask[None, :],
                    other=0,
                )
                dst_tile = tl.trans(src_tile.to(dst_dtype))
                tl.store(
                    dst_base + k_off[:, None] * dk + v_off[None, :],
                    dst_tile,
                    mask=k_mask[:, None] & v_mask[None, :],
                )


@triton.jit
def _scatter_final_ssm_state_trans_ksplit_kernel(
    dst_ptr,
    src_ptr,
    source_indices_ptr,
    dst_slot_stride,
    dst_h_stride,
    dst_k_stride,
    src_seq_stride,
    src_h_stride,
    src_v_stride,
    idx_stride,
    BLOCK_V: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Split K across programs while keeping full BLOCK_V contiguous MTE3 rows."""
    seq_id = tl.program_id(0)
    head_id = tl.program_id(1)
    k_tile = tl.program_id(2)

    slot_idx = tl.cast(tl.load(source_indices_ptr + seq_id * idx_stride), tl.int64)
    if slot_idx < 0:
        return

    src_base = (
        src_ptr
        + tl.cast(seq_id, tl.int64) * tl.cast(src_seq_stride, tl.int64)
        + tl.cast(head_id, tl.int64) * tl.cast(src_h_stride, tl.int64)
    )
    dst_base = (
        dst_ptr
        + slot_idx * tl.cast(dst_slot_stride, tl.int64)
        + tl.cast(head_id, tl.int64) * tl.cast(dst_h_stride, tl.int64)
    )
    v_off = tl.arange(0, BLOCK_V)
    k_off = k_tile * BLOCK_K + tl.arange(0, BLOCK_K)
    src_tile = tl.load(src_base + v_off[:, None] * src_v_stride + k_off[None, :])
    dst_tile = tl.trans(src_tile.to(dst_ptr.dtype.element_ty))
    tl.store(dst_base + k_off[:, None] * dst_k_stride + v_off[None, :], dst_tile)


@triton.jit
def _scatter_final_ssm_state_generic_kernel(
    dst_ptr,
    src_ptr,
    source_indices_ptr,
    dst_slot_stride,
    dst_h_stride,
    dst_v_stride,
    dst_k_stride,
    src_seq_stride,
    src_h_stride,
    src_v_stride,
    src_k_stride,
    idx_stride,
    dim_v,
    dim_k,
    BLOCK_V: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    seq_id = tl.program_id(0)
    head_id = tl.program_id(1)

    slot_idx = tl.cast(tl.load(source_indices_ptr + seq_id * idx_stride), tl.int64)
    if slot_idx < 0:
        return

    src_base = (
        src_ptr
        + tl.cast(seq_id, tl.int64) * tl.cast(src_seq_stride, tl.int64)
        + tl.cast(head_id, tl.int64) * tl.cast(src_h_stride, tl.int64)
    )
    dst_base = (
        dst_ptr
        + slot_idx * tl.cast(dst_slot_stride, tl.int64)
        + tl.cast(head_id, tl.int64) * tl.cast(dst_h_stride, tl.int64)
    )

    s_v = tl.cast(src_v_stride, tl.int64)
    s_k = tl.cast(src_k_stride, tl.int64)
    d_v = tl.cast(dst_v_stride, tl.int64)
    d_k = tl.cast(dst_k_stride, tl.int64)
    dst_dtype = dst_ptr.dtype.element_ty

    for v_start in range(0, dim_v, BLOCK_V):
        v_offsets = v_start + tl.arange(0, BLOCK_V)
        v_mask = v_offsets < dim_v
        for k_start in range(0, dim_k, BLOCK_K):
            k_offsets = k_start + tl.arange(0, BLOCK_K)
            k_mask = k_offsets < dim_k
            mask = v_mask[:, None] & k_mask[None, :]
            src_tile = tl.load(
                src_base + v_offsets[:, None] * s_v + k_offsets[None, :] * s_k,
                mask=mask,
                other=0,
            )
            tl.store(
                dst_base + v_offsets[:, None] * d_v + k_offsets[None, :] * d_k,
                src_tile.to(dst_dtype),
                mask=mask,
            )


def _is_contig_hvk(shape, strides) -> bool:
    _, num_heads, dim_v, dim_k = shape
    return (
        strides[3] == 1
        and strides[2] == dim_k
        and strides[1] == dim_v * dim_k
        and num_heads >= 1
    )


def scatter_final_ssm_state(
    ssm_states: torch.Tensor,
    final_state: torch.Tensor,
    source_indices: torch.Tensor,
) -> torch.Tensor:
    """Scatter [N, H, V, K] final recurrent states into ssm_states[source_indices].

    Skips negative (padded) slots on device so prefill avoids per-layer
    ``nonzero()`` D2H stream synchronizations and stays graph-capture safe.
    """
    num_sequences, num_heads, dim_v, dim_k = final_state.shape
    dst_strides = ssm_states.stride()
    src_strides = final_state.stride()
    idx_stride = int(source_indices.stride(0))
    _, num_vector_cores = get_device_properties()

    # Fast path 1: contiguous (H, V, K) planes -> 1D coalesced copy with cast.
    if _is_contig_hvk(final_state.shape, src_strides) and _is_contig_hvk(
        ssm_states.shape, dst_strides
    ):
        unit_numel = num_heads * dim_v * dim_k
        if num_sequences >= max(1, num_vector_cores // 2):
            block_elem = _CONTIG_LOOP_BLOCK_ELEM
            _scatter_final_ssm_state_contig_loop_kernel[(num_sequences,)](
                ssm_states,
                final_state,
                source_indices,
                int(dst_strides[0]),
                int(src_strides[0]),
                idx_stride,
                unit_numel,
                BLOCK_ELEM=block_elem,
                EVEN=(unit_numel % block_elem == 0),
                num_stages=2,
            )
        else:
            block_elem = _CONTIG_SPLIT_BLOCK_ELEM
            num_blocks = triton.cdiv(unit_numel, block_elem)
            _scatter_final_ssm_state_contig_1d_kernel[(num_sequences, num_blocks)](
                ssm_states,
                final_state,
                source_indices,
                int(dst_strides[0]),
                int(src_strides[0]),
                idx_stride,
                unit_numel,
                BLOCK_ELEM=block_elem,
                EVEN=(unit_numel % block_elem == 0),
            )
        return ssm_states

    # Fast path 2: transposed (-1, -2) dst (src K-contiguous, dst V-contiguous).
    # In-UB cast followed by tl.trans keeps both MTE2 loads and MTE3 stores
    # unit-stride contiguous.
    block_v = triton.next_power_of_2(dim_v)
    block_k = triton.next_power_of_2(dim_k)
    src_elem_bytes = final_state.element_size()
    dst_elem_bytes = ssm_states.element_size()
    tile_elems = block_v * block_k
    tile_src_bytes = tile_elems * src_elem_bytes
    if (
        dim_v > 1
        and dim_k > 1
        and src_strides[3] == 1
        and dst_strides[2] == 1
        and src_strides[2] >= dim_k
        and dst_strides[3] >= dim_v
        and tile_elems <= _TRANS_MAX_FULL_TILE_ELEMS
        and tile_src_bytes <= _TRANS_MAX_FULL_TILE_BYTES
    ):
        total_heads = num_sequences * num_heads
        inner_fits_i32 = (dim_v - 1) * int(src_strides[2]) + (dim_k - 1) < (
            1 << 31
        ) and (dim_k - 1) * int(dst_strides[3]) + (dim_v - 1) < (1 << 31)
        # Small batches benefit from splitting K by 2 while retaining full
        # dim_v contiguous MTE3 row width (256B for V=128, BF16).
        if (
            total_heads < max(1, num_vector_cores // 2)
            and dim_v == block_v
            and dim_k == block_k
            and dim_k >= _TRANS_KSPLIT_MIN_K
            and dim_k % _TRANS_KSPLIT_BLOCK_K == 0
            and inner_fits_i32
        ):
            _scatter_final_ssm_state_trans_ksplit_kernel[
                (num_sequences, num_heads, dim_k // _TRANS_KSPLIT_BLOCK_K)
            ](
                ssm_states,
                final_state,
                source_indices,
                int(dst_strides[0]),
                int(dst_strides[1]),
                int(dst_strides[3]),
                int(src_strides[0]),
                int(src_strides[1]),
                int(src_strides[2]),
                idx_stride,
                BLOCK_V=block_v,
                BLOCK_K=_TRANS_KSPLIT_BLOCK_K,
            )
            return ssm_states

        stages = (
            2
            if (tile_src_bytes + tile_elems * dst_elem_bytes)
            <= _TRANS_MULTISTAGE_MAX_BYTES
            else 1
        )
        _scatter_final_ssm_state_trans_pers_kernel[
            (min(num_vector_cores, total_heads),)
        ](
            ssm_states,
            final_state,
            source_indices,
            int(dst_strides[0]),
            int(dst_strides[1]),
            int(dst_strides[3]),
            int(src_strides[0]),
            int(src_strides[1]),
            int(src_strides[2]),
            idx_stride,
            dim_v,
            dim_k,
            num_heads=num_heads,
            total_tasks=total_heads,
            BLOCK_V=block_v,
            BLOCK_K=block_k,
            EVEN_V=(dim_v == block_v),
            EVEN_K=(dim_k == block_k),
            num_stages=stages,
        )
        return ssm_states

    # Fallback: arbitrary non-contiguous (V, K) strides.
    _scatter_final_ssm_state_generic_kernel[(num_sequences, num_heads)](
        ssm_states,
        final_state,
        source_indices,
        int(dst_strides[0]),
        int(dst_strides[1]),
        int(dst_strides[2]),
        int(dst_strides[3]),
        int(src_strides[0]),
        int(src_strides[1]),
        int(src_strides[2]),
        int(src_strides[3]),
        idx_stride,
        dim_v,
        dim_k,
        BLOCK_V=_GENERIC_BLOCK_V,
        BLOCK_K=min(_GENERIC_MAX_BLOCK_K, block_k),
    )
    return ssm_states
