import torch

from ..mx import unpack_mx


def _scores(query, keys, weights):
    # The score and each successive head accumulation round to BF16.
    scores = (query @ keys.T).relu().bfloat16()
    total = keys.new_zeros(len(keys), dtype=torch.bfloat16)
    for score, weight in zip(scores, weights):
        total = (total.float() + score.float() * weight).bfloat16()
    return total


def mqa_logits(q, kv, weights, starts, ends, block_indices, block_size):
    queries, keys = unpack_mx(q), unpack_mx(kv)
    width = len(keys) if block_indices is None else block_indices.size(1) * block_size
    out = queries.new_zeros((len(queries), width))
    weights = weights.cpu().float()
    if block_indices is not None:
        blocks = block_indices.cpu().long()
        offsets = torch.arange(block_size, device="cpu")
    for i, (start, end) in enumerate(zip(starts.tolist(), ends.tolist())):
        if block_indices is None:
            selected = keys[start:end]
        else:
            count = (end - start + block_size - 1) // block_size
            bases = blocks[i, :count] * block_size + start % block_size
            ids = (bases[:, None] + offsets).flatten()
            selected = keys[ids[ids < end]]
        out[i, : len(selected)] = _scores(queries[i], selected, weights[i])
    return out.to(device=q[0].device, dtype=torch.bfloat16)


def paged_mqa_logits(q, kv_cache, weights, context_lens, block_table, request_ids):
    queries = unpack_mx(q)[:, 0]
    pages, size = kv_cache.shape[:2]
    # Each page contains all key bytes followed by all scale bytes.
    raw = kv_cache.cpu().view(pages, -1)
    split = size * q[0].size(-1)
    data = raw[:, :split].view(q[0].dtype).reshape(pages, size, -1)
    scales = raw[:, split:].view(torch.int16).reshape(pages, size, -1)
    keys = unpack_mx((data, scales))
    out = queries.new_zeros((len(queries), block_table.size(1) * size))
    weights = weights.cpu().float()
    table = block_table.cpu().long()
    for i, (length,) in enumerate(context_lens.tolist()):
        page_ids = table[i, : (length + size - 1) // size]
        selected = keys[page_ids].flatten(0, 1)[:length]
        out[i, :length] = _scores(queries[i], selected, weights[i])
    return out.to(device=q[0].device, dtype=torch.bfloat16)
