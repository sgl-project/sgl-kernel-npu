import torch

from . import kernel


def _check_inputs(q, *tensors):
    # The upstream metadata kernels consume raw device pointers.
    if not isinstance(q, tuple) or len(q) != 2:
        raise TypeError("Expected q as a (data, scales) pair")
    query, scales = q
    if query.device.type != "npu" or any(
        t.device != query.device for t in (scales, *tensors)
    ):
        raise ValueError("All MQA inputs must be on the same NPU")
    return query


def mqa_logits(q, kv, weights, starts, ends, block_indices, block_size):
    if not isinstance(kv, tuple) or len(kv) != 2:
        raise TypeError("Expected kv as a (data, scales) pair")
    query = _check_inputs(q, *kv, weights, starts, ends)
    num_keys = kv[0].size(0)
    tokens = query.size(0)
    if starts.shape != (tokens,) or ends.shape != (tokens,):
        raise ValueError("Expected one start and end per query")
    if block_indices is None:
        return kernel("fp8_fp4_mqa_logits")(q, kv, weights, starts, ends, num_keys)

    if (
        block_indices.ndim != 2
        or block_indices.size(0) != tokens
        or block_indices.device != query.device
    ):
        raise ValueError("Expected one block list per query")
    # Keep the schedule paired with the exact block capacity and active core count.
    metadata = kernel("get_sparse_mqa_logits_metadata")(
        starts, ends, num_keys, block_indices, query.dtype, block_size
    )
    return kernel("fp8_fp4_sparse_mqa_logits")(
        q, kv, weights, metadata, block_indices.size(1), block_size
    )


def paged_mqa_logits(q, kv_cache, weights, context_lens, block_table, request_ids):
    query = _check_inputs(q, kv_cache, weights, context_lens, block_table, request_ids)
    tokens, _, heads, _ = query.shape
    if context_lens.shape != (tokens, 1) or request_ids.shape != (tokens,):
        raise ValueError("Expected one length and request ID per query")
    if (
        block_table.ndim != 2
        or block_table.size(0) != tokens
        or weights.shape != (tokens, heads)
    ):
        raise ValueError(
            "Expected one page table row and one weight per head for each query"
        )
    if (
        kv_cache.ndim != 4
        or kv_cache.dtype != torch.uint8
        or not kv_cache.is_contiguous()
    ):
        raise ValueError("Expected contiguous uint8 pages with shape [P,S,1,W]")
    metadata = kernel("get_paged_mqa_logits_metadata")(context_lens, heads, request_ids)
    capacity = block_table.size(1) * kv_cache.size(1)
    return kernel("fp8_fp4_paged_mqa_logits")(
        q, kv_cache, weights, context_lens, block_table, metadata, capacity, request_ids
    )
