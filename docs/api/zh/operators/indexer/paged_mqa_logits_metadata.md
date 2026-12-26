# paged_mqa_logits_metadata

为 Ascend 950（ARCH35）生成稠密打分的调度信息。输入取自 [prepare_paged_mqa_rows](prepare_paged_mqa_rows.md)，均为连续的 INT32 张量，包括可见长度 `[R,1]`、物理页表 `[R,L]` 和请求编号 `[R]`。同一请求的行必须相邻，引用的页映射必须一致。页表要覆盖每行的可见长度。

传入实际 Q 头数（DeepSeek V4.1 为 32）。仅在行映射、可见长度和头数保持有效时共享调度信息。准备和[打分](paged_mqa_logits.md)应使用同一后端。

默认 `impl="auto"` 使用已安装的 DeepGEMM-Ascend（`impl="deepgemm"`）。`impl="torch_native"` 仅供对照验证。

```python
from sgl_kernel_npu.operators.indexer import paged_mqa_logits_metadata

plan = paged_mqa_logits_metadata(lengths, pages, owners, q.size(1))
```
