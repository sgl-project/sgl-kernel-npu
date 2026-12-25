# INT8 候选块重排与调度

仅支持 A3、CANN 9.2.0 的 `impl="cann_ops_transformer_a3_int8"`。两个接口都必须显式指定实现和 `quant_mode=2`，不调用 `auto`、DSL 或参考实现。

[源索引器](quant_lightning_indexer.md)给出每条查询的候选块号和有效块数。重排层使用自己的查询、权重和缓存，在这些块内重新计算分数并取 Top-K。块号对应逻辑位置，不是物理页号；每块 8 个位置，与键缓存页大小无关。

```python
from sgl_kernel_npu.operators.indexer import (
    quant_sparse_lightning_indexer,
    quant_sparse_lightning_indexer_metadata,
)

# TND 查询，PA_BBND 分页键。cu 为累计查询偏移，used 为实际可见的键长度。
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

- 元数据的位置参数为 `num_heads_q, num_heads_k, head_dim, topk, quant_mode`。`candidate_block_length` 是源算子本轮返回的 `int32 [T,1]`。返回 1024 个 int32 的设备调度表，不能复用源算子或前一批的调度表。
- 计算的位置参数为 `q, k, weights, q_scale, k_scale, topk, quant_mode`，类型和布局与源索引器一致。另传同一轮的 `candidate_block_indices`（`int32 [T,1,2048]`）、长度、上面生成的 `metadata` 和键页表。`candidate_block_size` 默认为 8。
- 返回 `indices`（`int32 [T,1,topk]`，逻辑键位置）和 `values`（`return_value=0` 时为空）。不保证按位置递增。
