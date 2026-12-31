"""Independent FP32 reference with an explicit zero-value sink logit."""

import torch


def sparse_mla_with_sink(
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
    ids, table = indices, block_table
    q_ends, kv_ends = actual_seq_lengths_query, actual_seq_lengths_kv
    t, width = ids.shape
    rows = torch.arange(t, dtype=torch.int32, device=query.device)
    requests = torch.searchsorted(q_ends.contiguous(), rows, right=True).clamp_max(
        q_ends.numel() - 1
    )
    cols = torch.arange(width, dtype=torch.int32, device=query.device)
    valid = (cols < lengths[:, None]) & (ids >= 0)
    ids = ids.masked_fill(~valid, 0).long()
    if table is None:
        starts = torch.cat((kv_ends.new_zeros(1), kv_ends[:-1]))
        slots = ids + starts[requests, None]
    else:
        page = key.shape[1]
        slots = table[requests[:, None], ids // page].long() * page + ids % page
    # Masked entries may point to an unallocated page of an empty request.
    slots = slots.masked_fill(~valid, 0)
    q = torch.cat((query, query_rope), -1)
    k = key.reshape(-1, 512)
    rope = key_rope.reshape(-1, 64)
    result = []
    # Bound both gathered KV and FP32 output rows to 32K positions per chunk (one row minimum).
    chunk = max(1, 32768 // max(width, query.shape[1]))
    for start in range(0, t, chunk):
        r = slice(start, start + chunk)
        v = k[slots[r]].float()
        # A padded slot may alias uninitialized storage, and zero times NaN is NaN.
        v.masked_fill_(~valid[r, :, None], 0.0)
        keys = torch.cat((v, rope[slots[r]].float()), -1)
        scores = torch.bmm(q[r].float(), keys.transpose(1, 2)) * scale_value
        scores = scores.masked_fill(~valid[r, None, :], -torch.inf)
        logits = torch.cat(
            (scores, sink[None, :, None].expand(scores.shape[0], -1, -1)), -1
        )
        weights = logits.softmax(-1)[..., :-1]
        result.append(torch.bmm(weights, v).to(query.dtype))
    return torch.cat(result)
