# paged_sparse_mqa_logits_metadata

在 Ascend 950（ARCH35）上准备稀疏打分。沿用[稠密路径](paged_mqa_logits_metadata.md)的原始连续 INT32 可见长度 `[R,1]`、页表 `[R,L]` 和请求编号 `[R]`。传入每页键数和 [prepare_mqa_candidate_blocks](prepare_mqa_candidate_blocks.md) 输出的有序 INT32 块号 `[R,B]`。每行前 `min(B, ceil(length / block_size))` 个块号必须有效且严格递增，其余位置为填充。

首次[稀疏打分](paged_sparse_mqa_logits.md)会缓存选中的键。切换行、候选块或 K 数据时都要重新生成调度信息，包括更换 K 缓冲区。

默认 `impl="auto"` 使用已安装的 DeepGEMM-Ascend（`impl="deepgemm"`）。`impl="torch_native"` 仅供对照验证。

```python
from sgl_kernel_npu.operators.indexer import paged_sparse_mqa_logits_metadata

plan = paged_sparse_mqa_logits_metadata(lengths, pages, owners, page_size, blocks, block_size)
```
