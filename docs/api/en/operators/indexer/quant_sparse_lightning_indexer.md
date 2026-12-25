# INT8 candidate rescoring and scheduling

A3 with CANN 9.2.0 only. Both functions require `impl="cann_ops_transformer_a3_int8"` and `quant_mode=2`. Neither selects `auto`, DSL or a reference implementation.

The [source indexer](quant_lightning_indexer.md) returns candidate block IDs and valid block counts per query. The consumer uses its own queries, weights and cache to recompute the top-scoring keys within those blocks. A block ID represents eight logical positions, not a physical page number. The block size is independent of the cache page size.

```python
from sgl_kernel_npu.operators.indexer import (
    quant_sparse_lightning_indexer,
    quant_sparse_lightning_indexer_metadata,
)

# cu holds cumulative query offsets and used holds valid key lengths.
common = dict(impl="cann_ops_transformer_a3_int8", candidate_block_length=lengths,
              candidate_block_size=8, cu_seqlens_q=cu, seqused_k=used,
              layout_q="TND", layout_k="PA_BBND", mask_mode=3, cmp_ratio=1,
              max_seqlen_q=max_q)
meta = quant_sparse_lightning_indexer_metadata(
    32, 1, 128, 512, 2, batch_size=batch, max_seqlen_k=max_k, **common)
indices, values = quant_sparse_lightning_indexer(
    q, k, weights, q_scale, k_scale, 512, 2, block_table=table,
    candidate_block_indices=blocks, metadata=meta, **common)
```

- Metadata takes `num_heads_q, num_heads_k, head_dim, topk, quant_mode`. Supply the current source's `candidate_block_length` (`int32 [T,1]`). The result is a device schedule of 1024 int32 entries. Do not reuse the source schedule or a previous batch's schedule.
- Compute takes `q, k, weights, q_scale, k_scale, topk, quant_mode` with the same types and layouts as the source. Pass the matching `candidate_block_indices` (`int32 [T,1,2048]`), lengths, newly generated `metadata` and key page table. `candidate_block_size` defaults to 8.
- Returns `indices` (`int32 [T,1,topk]` logical key positions) and `values` (empty with `return_value=0`). Positions are not necessarily sorted.
