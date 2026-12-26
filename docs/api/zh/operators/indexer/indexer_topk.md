# indexer_topk

在 Ascend 950（ARCH35）上从每行前 `lengths[r]` 列中选取最高分。输入 BF16 得分 `[R,W]` 的列必须连续，行步长满足 DeepSelect 对齐要求。长度使用连续的 INT32 向量 `[R]`，取值从零到 W，k 必须为正。

返回按列号递增的 INT32 索引 `[R,k]`。有效列不足 k 或 k 超过 W 时在尾部填 -1。入选边界上的同分项允许任选。稀疏得分应配合紧凑长度使用。

默认 `impl="auto"` 使用已安装的 DeepSelect（`impl="deepselect"`）。`impl="torch_native"` 仅供对照验证。

```python
from sgl_kernel_npu.operators.indexer import indexer_topk

indices = indexer_topk(scores, lengths.view(-1), k)
```
