"""Triton implementation of the prefill block-score operator.

Derived from ``indexer/flash_block_score_prefill.py``. Small dot tiles
are padded for A3 compatibility while logical block sizes stay unchanged.
"""

from typing import Optional

import torch
import triton
import triton.language as tl

# Tunable launch configs for the score kernel (deterministic, cuda-graph safe).
_SCORE_NW = 4
_SCORE_NS = 2


# Copied from indexer/flash_block_score_decode.py; keep byte-identical.
def _next_power_of_2(x: int) -> int:
    return 1 << (int(x) - 1).bit_length()


# Copied from indexer/flash_block_score_decode.py; keep byte-identical.
def _choose_num_score_chunks(
    max_seqblock: int,
    blocks_per_chunk: int = 16,
    max_chunks: int = 32,
    all_seqblock_q: int = 1,
    num_kv_heads: int = 1,
    program_cap: int = 32768,
) -> int:
    """Pick power-of-two block-tile count for the chunked score-only kernel.
    Grid is capped by ``program_cap`` (Ascend launch limit)."""
    if max_seqblock <= 0:
        return 1
    balance = (max_seqblock + max(1, blocks_per_chunk) - 1) // max(1, blocks_per_chunk)
    n = max(1, min(balance, max(1, max_chunks)))
    per_chunk = max(1, all_seqblock_q * max(1, num_kv_heads))
    n = min(n, max(1, program_cap // per_chunk))
    return 1 << (n.bit_length() - 1)


@triton.jit
def _prefill_bnsd_score_kernel(
    q_ptr,  # [total_q, num_idx_heads, head_dim]
    k_cache_ptr,  # [num_pages, page_size, num_kv_heads, head_dim]
    block_table_ptr,  # [all_seqblock_q, max_num_blocks]
    qb_to_qstart_ptr,  # [all_seqblock_q]
    qb_to_qblock_ptr,  # [all_seqblock_q]
    qb_seq_lens_ptr,  # [all_seqblock_q]
    qb_qend_ptr,  # [all_seqblock_q] exclusive q upper bound (cu_seqlens[r+1])
    score_ptr,  # [num_idx_heads, total_q, max_seqblock_k]
    # scalars
    total_q,
    num_kv_heads,
    gqa_group_size,
    head_dim,
    all_seqblock_q,
    num_score_chunks,
    sm_scale,
    # strides
    stride_q_n,
    stride_q_h,
    stride_q_d,
    stride_k_block,
    stride_k_offset,
    stride_k_h,
    stride_k_d,
    stride_bt_q,
    stride_bt_n,
    stride_s_h,
    stride_s_q,
    stride_s_n,
    # constexpr meta
    block_size: tl.constexpr,
    BLOCK_SIZE_Q: tl.constexpr,
    BLOCK_SIZE_H: tl.constexpr,
    BLOCK_SIZE_D: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    SCORE_TYPE: tl.constexpr,
    # Consecutive KV blocks fused into one tl.dot per step (power of two).
    BLOCKS_PER_STEP: tl.constexpr,
):
    """Score one query-block x one kv_head tile."""
    tl.static_assert(SCORE_TYPE == "max" or SCORE_TYPE == "lse")
    tl.static_assert(BLOCK_SIZE_N >= block_size)

    pid_qbc = tl.program_id(0)
    pid_kh = tl.program_id(1)

    pid_qb = pid_qbc % all_seqblock_q
    pid_c = pid_qbc // all_seqblock_q

    seq_len = tl.load(qb_seq_lens_ptr + pid_qb).to(tl.int32)
    num_blocks = tl.cdiv(seq_len, block_size)
    chunk_size_blocks = tl.maximum(1, tl.cdiv(num_blocks, num_score_chunks))
    chunk_start_block = pid_c * chunk_size_blocks
    chunk_end_block = tl.minimum(chunk_start_block + chunk_size_blocks, num_blocks)
    if chunk_start_block >= chunk_end_block:
        return

    q_start = tl.load(qb_to_qstart_ptr + pid_qb).to(tl.int32)
    q_block_local = tl.load(qb_to_qblock_ptr + pid_qb).to(tl.int32)
    q_end = tl.load(qb_qend_ptr + pid_qb).to(tl.int32)

    off_d = tl.arange(0, BLOCK_SIZE_D)  # [D]
    off_n = tl.arange(0, BLOCK_SIZE_N)  # [N]
    # Flatten (query-row, head-within-group) to 1D: small-H 2D fails Ascend stride alignment.
    # Pad short dot tiles without changing the query stride or block mappings.
    if BLOCK_SIZE_Q * BLOCK_SIZE_H < 16:
        off_qh = tl.arange(0, 16)
    else:
        off_qh = tl.arange(0, BLOCK_SIZE_Q * BLOCK_SIZE_H)
    qi = off_qh // BLOCK_SIZE_H  # query row within the block
    hh = off_qh % BLOCK_SIZE_H  # head index within the GQA group
    pid_h_base = pid_kh * gqa_group_size
    q_token_raw = q_start + q_block_local * BLOCK_SIZE_Q + qi  # [BSQ*H]
    head_flat = pid_h_base + hh  # actual idx-head index per row
    # Q is packed across requests. Align each request's last query with its
    # last KV token, including the prefix already in the cache.
    query_pos = seq_len - (q_end - q_token_raw)
    # Clamp q_token to [q_start, q_end-1] so phantom tail rows stay in-request.
    row_valid = (q_token_raw < q_end) & (hh < gqa_group_size)
    if BLOCK_SIZE_Q * BLOCK_SIZE_H < 16:
        row_valid = row_valid & (qi < BLOCK_SIZE_Q)
    q_token_flat = tl.maximum(q_start, tl.minimum(q_token_raw, q_end - 1))

    # Q load: [BSQ*H, D]
    q_offsets = (
        q_token_flat[:, None] * stride_q_n
        + head_flat[:, None] * stride_q_h
        + off_d[None, :] * stride_q_d
    )
    q = tl.load(
        q_ptr + q_offsets,
        mask=row_valid[:, None] & (off_d[None, :] < head_dim),
        other=0.0,
    )

    sm_scale_log2e = sm_scale * 1.4426950409

    if BLOCKS_PER_STEP == 1:
        # Single-block path: one KV block (block_size tokens) per dot.
        num_steps = chunk_end_block - chunk_start_block
        for step in tl.range(num_steps):
            logical_block = chunk_start_block + step
            physical_block = tl.load(
                block_table_ptr + pid_qb * stride_bt_q + logical_block * stride_bt_n
            ).to(tl.int64)

            key_pos = logical_block * block_size + off_n  # [N]
            pos_mask = key_pos < seq_len
            if BLOCK_SIZE_N > block_size:
                # Padded columns must not read into another physical page.
                pos_mask = (off_n < block_size) & pos_mask

            k_offsets = (
                physical_block * stride_k_block
                + off_n[None, :] * stride_k_offset
                + pid_kh * stride_k_h
                + off_d[:, None] * stride_k_d
            )
            k = tl.load(
                k_cache_ptr + k_offsets,
                mask=(off_d[:, None] < head_dim) & pos_mask[None, :],
                other=0.0,
            )

            qk = tl.dot(q, k) * sm_scale_log2e  # [BSQ*H, N], 2D dot

            # Causal: query token >= key position.
            causal = query_pos[:, None] >= key_pos[None, :]
            qk = tl.where(causal & pos_mask[None, :], qk, float("-inf"))

            sub_max = tl.max(qk, axis=1)  # [BSQ*H]
            if SCORE_TYPE == "max":
                score = sub_max
            else:
                score = sub_max + tl.log2(
                    tl.sum(tl.exp2(qk - sub_max[:, None]), axis=1)
                )
                score = tl.where(score != score, float("-inf"), score)

            s_offsets = (
                head_flat * stride_s_h
                + q_token_raw * stride_s_q
                + logical_block * stride_s_n
            )
            tl.store(
                score_ptr + s_offsets,
                score.to(score_ptr.dtype.element_ty),
                mask=row_valid,
            )
    else:
        # Multi-block path: BLOCKS_PER_STEP consecutive KV blocks per tl.dot.
        sub_id = off_n // block_size  # [BLOCK_SIZE_N] which sub-block in [0, BPS)
        inn = off_n % block_size  # [BLOCK_SIZE_N] offset within the block
        num_steps = tl.cdiv(chunk_end_block - chunk_start_block, BLOCKS_PER_STEP)
        for step in tl.range(num_steps):
            logical_base = chunk_start_block + step * BLOCKS_PER_STEP
            logical_block_n = logical_base + sub_id  # [BLOCK_SIZE_N]
            # Clamp the block-table index to a valid block (out-of-range masked below).
            logical_block_load = tl.minimum(logical_block_n, chunk_end_block - 1)
            physical_block_n = tl.load(
                block_table_ptr
                + pid_qb * stride_bt_q
                + logical_block_load * stride_bt_n
            ).to(tl.int64)

            key_pos = logical_base * block_size + off_n  # [BLOCK_SIZE_N]
            pos_mask = key_pos < seq_len

            k_offsets = (
                physical_block_n[None, :] * stride_k_block
                + inn[None, :] * stride_k_offset
                + pid_kh * stride_k_h
                + off_d[:, None] * stride_k_d
            )
            k = tl.load(
                k_cache_ptr + k_offsets,
                mask=(off_d[:, None] < head_dim) & pos_mask[None, :],
                other=0.0,
            )

            qk = tl.dot(q, k) * sm_scale_log2e  # [BSQ*H, BLOCKS_PER_STEP*block_size]

            causal = query_pos[:, None] >= key_pos[None, :]
            qk = tl.where(causal & pos_mask[None, :], qk, float("-inf"))

            # Reduce + store one score per logical block.
            for j in tl.static_range(BLOCKS_PER_STEP):
                logical_block_j = logical_base + j
                col_lo = j * block_size
                col_sel = (off_n >= col_lo) & (off_n < col_lo + block_size)
                qk_j = tl.where(col_sel[None, :], qk, float("-inf"))
                sub_max_j = tl.max(qk_j, axis=1)  # [BSQ*H]
                if SCORE_TYPE == "max":
                    score_j = sub_max_j
                else:
                    score_j = sub_max_j + tl.log2(
                        tl.sum(tl.exp2(qk_j - sub_max_j[:, None]), axis=1)
                    )
                    score_j = tl.where(score_j != score_j, float("-inf"), score_j)
                s_offsets_j = (
                    head_flat * stride_s_h
                    + q_token_raw * stride_s_q
                    + logical_block_j * stride_s_n
                )
                tl.store(
                    score_ptr + s_offsets_j,
                    score_j.to(score_ptr.dtype.element_ty),
                    mask=row_valid & (logical_block_j < chunk_end_block),
                )


def _checked_prefill_max_blocks(
    cu_seqlens: torch.Tensor, seq_lens: torch.Tensor, page_size: int
) -> int:
    """Size the score tensor and reject requests with a negative prefix length."""
    q_lens = cu_seqlens[1:] - cu_seqlens[:-1]
    invalid = q_lens > seq_lens
    # Read the flag with the score width to avoid a second sync on valid inputs.
    max_len, has_invalid = torch.stack(
        (seq_lens.max(), invalid.any().to(seq_lens.dtype))
    ).tolist()
    if has_invalid:
        i = invalid.tolist().index(True)
        raise ValueError(
            f"request {i}: q_len={q_lens[i].item()} exceeds seq_len={seq_lens[i].item()}"
        )
    return (max_len + page_size - 1) // page_size


# Copied from indexer/flash_block_score_prefill.py; keep byte-identical.
def _build_qblock_mappings(
    cu_seqlens: torch.Tensor,
    seq_lens: torch.Tensor,
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    block_size_q: int,
    page_size: int,
    max_blocks: int,
    device,
):
    """Precompute per-query-block varlen mappings (cheap PyTorch)."""
    seq_lens_l = seq_lens.to(device=device, dtype=torch.long)
    cu_q = cu_seqlens.to(device=device, dtype=torch.long)
    reqs = req_pool_indices.to(device=device, dtype=torch.long)

    q_lens = cu_q[1:] - cu_q[:-1]  # [bs]
    qb_per_req = (q_lens + block_size_q - 1) // block_size_q  # [bs]
    all_seqblock_q = int(qb_per_req.sum().item())

    # Owning request + q-start (token) per query-block.
    qb_to_req = reqs.repeat_interleave(qb_per_req)  # [all_seqblock_q]
    qb_to_qstart = cu_q[:-1].repeat_interleave(qb_per_req)
    # Per-q-block exclusive upper bound (cu_seqlens[r+1]); masks partial tail rows.
    qb_qend = cu_q[1:].repeat_interleave(qb_per_req)
    qb_seq_lens = seq_lens_l.repeat_interleave(qb_per_req)
    # Local q-block index within its request.
    cu_blocks = torch.zeros_like(qb_per_req)
    cu_blocks[1:] = qb_per_req[:-1].cumsum(0)
    arange_all = torch.arange(all_seqblock_q, device=device, dtype=torch.long)
    qb_to_qblock = arange_all - cu_blocks.repeat_interleave(qb_per_req)

    # block_table[qb, blk] = physical page of logical block blk of qb's request.
    blk_cols = torch.arange(max_blocks, device=device, dtype=torch.long) * page_size
    max_cols = req_to_token.shape[1]
    blk_cols = blk_cols.clamp(max=max_cols - 1)
    # Broadcast row/column indices to avoid materializing the full [Q, ctx] slab.
    token_slots = req_to_token[
        qb_to_req[:, None], blk_cols
    ]  # [all_seqblock_q, max_blocks]
    block_table = (token_slots // page_size).to(torch.int32)

    return (
        qb_to_qstart.to(torch.int32),
        qb_to_qblock.to(torch.int32),
        qb_seq_lens.to(torch.int32),
        qb_qend.to(torch.int32),
        block_table,
        all_seqblock_q,
    )


def flash_prefill_bnsd_score(
    q: torch.Tensor,  # [total_q, num_idx_heads, head_dim]
    k_cache_bnsd: torch.Tensor,  # [num_pages, page_size, num_kv_heads, head_dim]
    cu_seqlens: torch.Tensor,  # [bs+1]
    seq_lens: torch.Tensor,  # [bs] total KV len
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    block_size_q: int,
    block_size_k: int,  # == page_size
    sm_scale: float,
    score_type: str = "max",
    num_score_chunks: Optional[int] = None,
    qblock_mappings: Optional[tuple] = None,
) -> torch.Tensor:
    """Block-sparse PREFILL indexer scoring -> score [num_idx_heads, total_q, max_seqblock_k]."""
    total_q, num_idx_heads, head_dim = q.shape
    num_kv_heads = k_cache_bnsd.shape[2]
    assert num_idx_heads % num_kv_heads == 0
    # The kernel only has a compile-time tl.static_assert for the score type;
    # reject here so an unsupported value fails before the JIT compile.
    assert score_type in ("max", "lse"), f"unsupported score_type: {score_type!r}"
    gqa_group_size = num_idx_heads // num_kv_heads
    page_size = block_size_k
    max_seqblock_k = _checked_prefill_max_blocks(cu_seqlens, seq_lens, page_size)
    max_blocks = max_seqblock_k
    device = q.device

    if qblock_mappings is None:
        (
            qb_to_qstart,
            qb_to_qblock,
            qb_seq_lens,
            qb_qend,
            block_table,
            all_seqblock_q,
        ) = _build_qblock_mappings(
            cu_seqlens,
            seq_lens,
            req_to_token,
            req_pool_indices,
            block_size_q,
            page_size,
            max_blocks,
            device,
        )
    else:
        (
            qb_to_qstart,
            qb_to_qblock,
            qb_seq_lens,
            qb_qend,
            block_table,
            all_seqblock_q,
        ) = qblock_mappings

    if all_seqblock_q == 0:
        return torch.empty(
            (num_idx_heads, total_q, max_seqblock_k), device=device, dtype=torch.float32
        )

    if num_score_chunks is None:
        num_score_chunks = _choose_num_score_chunks(
            max_seqblock_k,
            all_seqblock_q=all_seqblock_q,
            num_kv_heads=num_kv_heads,
        )
    num_score_chunks = max(1, min(num_score_chunks, max_seqblock_k))

    BLOCK_SIZE_Q = _next_power_of_2(block_size_q)

    # P3 multi-block score tiling (env MINIMAX_NPU_PREFILL_SCORE_BLOCKS_PER_STEP).
    import os as _os

    _bps_raw = _os.environ.get("MINIMAX_NPU_PREFILL_SCORE_BLOCKS_PER_STEP")
    blocks_per_step = int(_bps_raw) if _bps_raw else 1
    assert blocks_per_step in (1, 2, 4), (
        "MINIMAX_NPU_PREFILL_SCORE_BLOCKS_PER_STEP must be one of 1/2/4, "
        f"got {blocks_per_step!r}"
    )
    # Multi-page gathers need per-element K offsets. A 128 x 128 gather
    # overflows UB on arch35, so cap it at the next smaller power-of-two
    # tile. The single-page path uses a scalar page ID and needs no cap.
    if blocks_per_step > 1:
        page_elements = triton.next_power_of_2(head_dim) * page_size
        while blocks_per_step > 1 and blocks_per_step * page_elements > 128 * 64:
            blocks_per_step //= 2

    score = torch.full(
        (num_idx_heads, total_q, max_seqblock_k),
        float("-inf"),
        device=device,
        dtype=torch.float32,
    )

    block_size_n = triton.next_power_of_2(page_size * blocks_per_step)
    if blocks_per_step == 1:
        # Avoid unaligned vector accesses on A3 with CANN 9.2.
        block_size_n = max(32, block_size_n)

    grid = (all_seqblock_q * num_score_chunks, num_kv_heads)
    _prefill_bnsd_score_kernel[grid](
        q,
        k_cache_bnsd,
        block_table,
        qb_to_qstart,
        qb_to_qblock,
        qb_seq_lens,
        qb_qend,
        score,
        total_q,
        num_kv_heads,
        gqa_group_size,
        head_dim,
        all_seqblock_q,
        num_score_chunks,
        sm_scale,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k_cache_bnsd.stride(0),
        k_cache_bnsd.stride(1),
        k_cache_bnsd.stride(2),
        k_cache_bnsd.stride(3),
        block_table.stride(0),
        block_table.stride(1),
        score.stride(0),
        score.stride(1),
        score.stride(2),
        block_size_k,
        BLOCK_SIZE_Q,
        triton.next_power_of_2(gqa_group_size),
        triton.next_power_of_2(head_dim),
        block_size_n,
        score_type,
        blocks_per_step,
        num_warps=_SCORE_NW,
        num_stages=_SCORE_NS,
    )
    return score
