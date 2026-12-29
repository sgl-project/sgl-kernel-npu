# engram_offload_dequant

在 Ascend 950（ARCH35）上，`impl="auto"` 选择 `triton`，使用 `impl="torch_native"` 对照。所有张量须位于同一张 NPU 上，输出缓冲区须独立。

```python
from sgl_kernel_npu.operators.embedding import engram_offload_dequant

engram_offload_dequant(staging, scale, ids, out, num_embed=scale.shape[0])
```

按查表顺序解码 E4M3FN 字节。ID 只负责选择缩放因子行。每 32 个值共用一个
指数 e，在 FP32 下乘以 2^(e−127)，再舍入为 BF16。使用有限编码和 0 至 254 的指数。
超出 [0, num_embed) 的 ID 对应行写零。

| 参数 | 约束 |
| --- | --- |
| staging | 连续 uint8 [T×C×D]，存放查表得到的编码 |
| scale | 连续 uint8 [num_embed, D/32]，存放 E8M0 字节 |
| ids | int64 [T, C]，支持非连续切片 |
| out | 连续 BF16 [T, C, D]，D 是不小于 32 的 2 的幂 |
| num_embed | 缩放表行数，必须为正 |

返回 `None`，直接写入 `out`。参考实现使用 CPU 解码并将结果复制回 NPU。
