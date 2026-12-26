# paged_mqa_logits

在 Ascend 950（ARCH35）上计算稠密 MXFP4 索引得分。传入 [fused_index_qw](fused_index_qw.md) 设置 `native_weights=True` 时返回的 UINT8 打包 Q `[R,H,64]`、UINT8 E8M0 缩放因子 `[R,H,2,2]` 和 BF16 权重 `[R,H]`。UINT8 缓存每页有 `S*68` 字节，先存全部 S 个键，再存全部缩放因子。C1 的 S 为 128，C2 为 64。引用的物理页号必须有效。

调度信息由 [paged_mqa_logits_metadata](paged_mqa_logits_metadata.md) 生成。页表有 L 列时，返回 BF16 得分 `[R,L*S]`。每行只有前 `lengths[r]` 项有效。

默认 `impl="auto"` 使用已安装的 DeepGEMM-Ascend（`impl="deepgemm"`）。`impl="torch_native"` 仅供对照验证。

```python
from sgl_kernel_npu.operators.indexer import paged_mqa_logits

scores = paged_mqa_logits(q, scales, weights, cache, plan)
```
