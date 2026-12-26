# paged_sparse_mqa_logits

在 Ascend 950（ARCH35）上按[稠密打分的输入布局](paged_mqa_logits.md)和[稀疏调度信息](paged_sparse_mqa_logits_metadata.md)计算 MXFP4 得分。缓存页大小必须与调度信息一致。仅当 K 数据保持不变时，不同 Q 和权重可以复用同一次选取的键。

返回按候选块紧凑排列的 BF16 得分 `[R,B*block_size]`。将紧凑长度传给 [indexer_topk](indexer_topk.md)，再用 [restore_mqa_indices](restore_mqa_indices.md) 将列号转换为逻辑 token 位置。

默认 `impl="auto"` 使用已安装的 DeepGEMM-Ascend（`impl="deepgemm"`）。`impl="torch_native"` 仅供对照验证。

```python
from sgl_kernel_npu.operators.indexer import paged_sparse_mqa_logits

scores = paged_sparse_mqa_logits(q, scales, weights, cache, plan)
```
