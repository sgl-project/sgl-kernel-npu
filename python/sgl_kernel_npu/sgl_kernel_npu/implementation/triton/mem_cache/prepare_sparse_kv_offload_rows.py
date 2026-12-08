import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["T", "B", "PREFIX_N", "PAD_WIDTH"])
def _prepare_sparse_kv_offload_kernel(
    reqs,
    seq,
    pos,
    loc,
    ext,
    prefix,
    source,
    dest,
    positions,
    valid,
    T,
    B,
    Q: tl.constexpr,
    REQ_ROWS: tl.constexpr,
    CONTEXT: tl.constexpr,
    CAPACITY: tl.constexpr,
    REQ_S: tl.constexpr,
    SEQ_S: tl.constexpr,
    POS_S: tl.constexpr,
    LOC_S: tl.constexpr,
    EXT_S: tl.constexpr,
    PREFIX_S: tl.constexpr,
    PREFIX_N,
    PREFILL: tl.constexpr,
    COMPACT: tl.constexpr,
    PAD_WIDTH,
    B_BLOCK: tl.constexpr,
    T_BLOCK: tl.constexpr,
):
    t = tl.program_id(0) * T_BLOCK + tl.arange(0, T_BLOCK)
    in_bounds = t < T
    if PREFILL:
        if COMPACT:
            row = tl.full((T_BLOCK,), 0, tl.int32)
            start = tl.full((T_BLOCK,), 0, tl.int64)
            chunk_start = tl.full((), 0, tl.int64)
            for base in range(0, B, B_BLOCK):
                ids = base + tl.arange(0, B_BLOCK)
                lens = tl.load(ext + ids * EXT_S, ids < B, other=0).to(tl.int64)
                # CANN 9.1 cannot lower an int64 tl.cumsum; keep only the
                # tile-local scan in int32, then restore the int64 accumulator.
                ends = chunk_start + tl.cumsum(lens.to(tl.int32), 0).to(tl.int64)
                completed = (ids[None, :] < B) & (t[:, None] >= ends[None, :])
                row += tl.sum(completed.to(tl.int32), 1)
                start += tl.sum(tl.where(completed, lens[None, :], 0), 1)
                chunk_start += tl.sum(lens, 0)
            offset = t - start
        else:
            row = t // PAD_WIDTH
            offset = t % PAD_WIDTH
        req = tl.load(reqs + row * REQ_S, (row < B) & in_bounds, other=0)
        length = tl.load(ext + row * EXT_S, (row < B) & in_bounds, other=0)
        pre = tl.load(prefix + row * PREFIX_S, (row < PREFIX_N) & in_bounds, other=0)
        position = (pre + offset).to(tl.int64)
        live = (req > 0) & (req < REQ_ROWS) & (offset < length)
        live = live & (position >= 0) & (position < CONTEXT)
    else:
        row = t // Q
        inside = (t < B * Q) & in_bounds
        req = tl.load(reqs + row * REQ_S, inside, other=0)
        length = tl.load(seq + row * SEQ_S, inside, other=0)
        position = tl.load(pos + t * POS_S, inside, other=-1).to(tl.int64)
        live = inside & (req > 0) & (req < REQ_ROWS) & (length > 0)
        live = live & (position >= 0) & (position < CONTEXT)
    location = tl.load(loc + t * LOC_S, in_bounds, other=-1).to(tl.int64)
    live = live & (location >= 0) & (location < CAPACITY)
    tl.store(source + t, t, in_bounds)
    tl.store(dest + t, location, in_bounds)
    tl.store(positions + t, position, in_bounds)
    tl.store(valid + t, live, in_bounds)


def prepare_sparse_kv_offload_rows(
    tokens,
    device,
    request_ids,
    seq_lens,
    positions,
    out_cache_loc,
    *,
    request_rows,
    context_len,
    host_capacity,
    query_width=1,
    extend_seq_lens=None,
    extend_prefix_lens=None,
    compact_prefill=False,
):
    """Prepare row metadata for a single sparse KV offload forward."""
    batch = request_ids.numel()
    prefill = extend_seq_lens is not None
    source = torch.empty(tokens, dtype=torch.int64, device=device)
    destination = torch.empty_like(source)
    token_positions = torch.empty_like(source)
    valid = torch.empty(tokens, dtype=torch.bool, device=device)
    if tokens:
        token_block = 32
        _prepare_sparse_kv_offload_kernel[(triton.cdiv(tokens, token_block),)](
            request_ids,
            seq_lens,
            positions if positions is not None else request_ids,
            out_cache_loc,
            extend_seq_lens if prefill else request_ids,
            extend_prefix_lens if prefill else request_ids,
            source,
            destination,
            token_positions,
            valid,
            tokens,
            batch,
            query_width,
            request_rows,
            context_len,
            host_capacity,
            request_ids.stride(0),
            seq_lens.stride(0),
            positions.stride(0) if positions is not None else 0,
            out_cache_loc.stride(0),
            extend_seq_lens.stride(0) if prefill else 0,
            extend_prefix_lens.stride(0) if prefill else 0,
            extend_prefix_lens.numel() if prefill else 0,
            prefill,
            compact_prefill,
            tokens // batch if prefill and not compact_prefill else 1,
            min(32, triton.next_power_of_2(batch)) if compact_prefill else 1,
            token_block,
        )
    return source, destination, token_positions, valid
