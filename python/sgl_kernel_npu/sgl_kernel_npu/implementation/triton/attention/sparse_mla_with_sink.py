"""Triton kernels for sparse MLA with a per-head sink."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["K", "RowStride"])
def _mask_indices(Ids, Lengths, Slots, RowStride, ColStride, K, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    length = tl.load(Lengths + row)
    # CANN can stop at the first -1. Pack live IDs from the left and padding
    # from the right, so every output slot is written exactly once.
    count = 0
    for tile in range(tl.cdiv(K, BLOCK)):
        col = tile * BLOCK + tl.arange(0, BLOCK)
        valid = col < K
        ids = tl.load(
            Ids + row * RowStride + col.to(tl.int64) * ColStride, valid, other=-1
        )
        live = (col < length) & (ids >= 0)
        size = tl.sum(live.to(tl.int32), 0)
        # Contiguous prefixes need neither a scan nor a scatter.
        if count + size == tl.minimum(length, (tile + 1) * BLOCK):
            tl.store(Slots + row * K + col, tl.where(live, ids, -1), valid)
        else:
            rank = count + tl.cumsum(live.to(tl.int32), 0)
            dst = tl.where(live, rank - 1, K - 1 - col + rank)
            tl.store(Slots + row * K + dst, tl.where(live, ids, -1), valid)
        count += size


def mask_indices(indices, lengths):
    t, k = indices.shape
    slots = indices.new_empty((t, 1, k))
    block = min(512, max(64, triton.next_power_of_2(k)))
    _mask_indices[(t,)](
        indices,
        lengths.contiguous(),
        slots,
        indices.stride(0),
        indices.stride(1),
        k,
        block,
    )
    return slots


@triton.jit(do_not_specialize=["N"])
def _apply_sink(
    Out,
    Max,
    Sum,
    Sink,
    Lengths,
    N,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = rows < N
    m = tl.load(Max + rows, mask, other=0.0)
    s = tl.load(Sum + rows, mask, other=0.0)
    sink = tl.load(Sink + rows % H, mask, other=0.0)
    length = tl.load(Lengths + rows // H, mask, other=0)
    live = (length > 0) & (s > 0)
    # Subtract before adding log(sum) to retain small corrections for large equal logits.
    delta = (m - sink) + tl.log(tl.where(live, s, 1.0))
    weight = tl.sigmoid(delta)
    offsets = rows[:, None].to(tl.int64) * D + tl.arange(0, D)[None, :]
    x = tl.load(Out + offsets, mask[:, None], other=0.0).to(tl.float32)
    y = tl.where(live[:, None], x * weight[:, None], 0.0)
    tl.store(Out + offsets, y, mask[:, None])


def apply_sink(out, maximum, total, sink, lengths):
    t, h, d = out.shape
    out = out.contiguous()
    # 16 head rows keep each FP32 tile at 16 * 512 * 4 = 32 KiB, leaving UB for casts and masks.
    block = 16
    _apply_sink[(triton.cdiv(t * h, block),)](
        out,
        maximum.contiguous(),
        total.contiguous(),
        sink.contiguous(),
        lengths.contiguous(),
        t * h,
        h,
        d,
        block,
    )
    return out


@triton.jit(do_not_specialize=["W", "TableStride", "ColStride"])
def _gather(
    K,
    Rope,
    Ids,
    Lengths,
    Requests,
    KVEnds,
    Table,
    Output,
    Mask,
    W,
    PAGE: tl.constexpr,
    TableStride,
    ColStride,
    BLOCK: tl.constexpr,
):
    # Translate logical positions once. Padding can alias absent pages.
    row = tl.program_id(0).to(tl.int64)
    req = tl.load(Requests + row).to(tl.int64) if Requests is not None else 0
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    offset = row * W + col
    length = tl.load(Lengths + row)
    ids = tl.load(Ids + offset, (col < W) & (col < length), other=-1)
    valid = ids >= 0
    if PAGE:
        page = tl.load(
            Table + req * TableStride + (ids // PAGE).to(tl.int64) * ColStride,
            valid,
            other=0,
        )
        slot = page * PAGE + ids % PAGE
    else:
        start = tl.load(KVEnds + req - 1, req > 0, other=0)
        slot = start + ids
    tl.store(Mask + offset, ~valid, col < W)
    if K is None:
        tl.store(Output + offset, tl.where(valid, slot, 0), col < W)
    else:
        slot = slot.to(tl.int64)
        d = tl.arange(0, 512)
        r = tl.arange(0, 64)
        k = tl.load(K + slot[:, None] * 512 + d[None, :], valid[:, None], other=0)
        kr = tl.load(Rope + slot[:, None] * 64 + r[None, :], valid[:, None], other=0)
        dst = Output + offset.to(tl.int64)[:, None] * 576
        tl.store(dst + d[None, :], k, col[:, None] < W)
        tl.store(dst + 512 + r[None, :], kr, col[:, None] < W)


def sparse_mla_arch35(
    query,
    key,
    query_rope,
    key_rope,
    indices,
    lengths,
    sink,
    scale_value,
    *,
    actual_seq_lengths_query,
    actual_seq_lengths_kv,
    block_table=None,
):
    # ARCH35 paged attention cannot return the statistics for sink correction.
    q = torch.cat((query, query_rope), -1)
    key = key.contiguous()
    rope = key_rope.contiguous()
    ids = indices.contiguous()
    ends = actual_seq_lengths_query.contiguous()
    kv_ends = actual_seq_lengths_kv.contiguous()
    table = block_table
    lengths = lengths.contiguous()
    t, w = ids.shape
    # Resolve each query once, including repeated ends for empty requests.
    requests = None
    if ends.numel() > 1:
        rows = torch.arange(t, device=q.device, dtype=torch.int32)
        requests = torch.searchsorted(
            ends, rows, right=True, out_int32=True
        ).clamp_max_(ends.numel() - 1)
    # Small gathers avoid extra launches. Larger ones use contiguous index_select.
    small = t <= 8
    # A direct tile gathers 16 x 576 BF16 values. Index-only tiles fit 512 slots.
    block = 16 if small else 512
    # 65,536 positions use 128 MiB for FP32 values. Process at least one row.
    chunk = max(1, 65536 // max(w, query.shape[1]))
    result = []
    for base in range(0, t, chunk):
        n = min(t - base, chunk)
        output = q.new_empty((n, w, 576)) if small else ids.new_empty((n, w))
        mask = ids.new_empty((n, 1, w), dtype=torch.bool)
        _gather[(n, triton.cdiv(w, block))](
            key if small else None,
            rope,
            ids[base:],
            lengths[base:],
            requests[base:] if requests is not None else None,
            kv_ends,
            table,
            output,
            mask,
            w,
            key.shape[1] if table is not None else 0,
            table.stride(0) if table is not None else 0,
            table.stride(1) if table is not None else 0,
            block,
        )
        if small:
            packed = output
            v = packed[..., :512]
        else:
            slots = output.flatten()
            v = key.view(-1, 512).index_select(0, slots).view(n, w, 512)
            r = rope.view(-1, 64).index_select(0, slots).view(n, w, 64)
            packed = torch.cat((v, r), -1)
            del r, output, slots
            # A padded slot can contain NaNs even when its probability is zero.
            v.masked_fill_(mask.transpose(1, 2), 0)
        scores = torch.bmm(
            q[base : base + n], packed.transpose(1, 2), out_dtype=torch.float32
        )
        del packed  # Release the combined keys before expanding values to FP32.
        scores.mul_(scale_value).masked_fill_(mask, -torch.inf)
        logits = torch.cat((scores, sink[None, :, None].expand(n, -1, -1)), -1)
        # Rounding probabilities before reduction loses accuracy when values cancel.
        p = logits.softmax(-1)[..., :-1]
        del scores, logits
        result.append(torch.bmm(p, v.float()).to(q.dtype))
        del p, v, mask
    return result[0] if len(result) == 1 else torch.cat(result)
