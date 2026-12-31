"""Triton implementation of scatter_final_ssm_state."""

import torch
import triton
import triton.language as tl

# Tiling and UB budget constants (sized for arch22's 192 KiB UB per AIV).
# Contiguous 1D fast path: 16384 elems = 64 KiB FP32 + 32 KiB BF16 = 96 KiB
# single-stage tile, keeping one compiled specialization independent of N and H.
_CONTIG_BLOCK_ELEM = 16384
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

    # Fast path: contiguous (H, V, K) planes -> 1D coalesced copy with cast.
    if _is_contig_hvk(final_state.shape, src_strides) and _is_contig_hvk(
        ssm_states.shape, dst_strides
    ):
        unit_numel = num_heads * dim_v * dim_k
        num_blocks = triton.cdiv(unit_numel, _CONTIG_BLOCK_ELEM)
        _scatter_final_ssm_state_contig_1d_kernel[(num_sequences, num_blocks)](
            ssm_states,
            final_state,
            source_indices,
            int(dst_strides[0]),
            int(src_strides[0]),
            idx_stride,
            unit_numel,
            BLOCK_ELEM=_CONTIG_BLOCK_ELEM,
            EVEN=(unit_numel % _CONTIG_BLOCK_ELEM == 0),
        )
        return ssm_states

    # Fallback: arbitrary non-contiguous (V, K) strides (including transposed views).
    block_k = min(_GENERIC_MAX_BLOCK_K, triton.next_power_of_2(dim_k))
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
        BLOCK_K=block_k,
    )
    return ssm_states
