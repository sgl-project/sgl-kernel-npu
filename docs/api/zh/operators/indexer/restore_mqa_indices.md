# restore_mqa_indices

原地将紧凑排列下的 INT32 索引 [R,K] 还原为逻辑 token 位置。列连续且行间不能重叠。
输入由 prepare_mqa_candidate_blocks 返回的连续候选块 [R,C]，C 大于零，块大小为 8 或 16。返回原张量，负值、越界和填充块对应 -1。块大小为 8、块编号为 [2,5,9] 时，紧凑索引 10 还原为 42。

适用于 Ascend 950（arch35）。所有输入位于同一张 NPU。默认 `impl="auto"` 在 TileLang-Ascend 可用且行步长 8 元素对齐、`C <= 4096` 时优先使用 TileLang，否则回退到 Triton；也可显式指定 `impl="tilelang"`、`impl="triton"` 或 `impl="torch_native"`（精度对照）。

```python
from sgl_kernel_npu.operators.indexer import restore_mqa_indices

restore_mqa_indices(indices, blocks, block_size)
```
