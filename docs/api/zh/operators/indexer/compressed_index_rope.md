# compressed_index_rope

在 Ascend 950（arch35）上为压缩 KV 和 Index-K 复用一次 RoPE 查表。
默认使用 Triton，指定 `impl="torch_native"` 可进行精度对比。

```python
from sgl_kernel_npu.operators.indexer import compressed_index_rope

kv, cos, sin, index_slots = compressed_index_rope(
    latent, positions, slots, cos_table, sin_table, impl="auto"
)
```

所有输入均为同一 NPU 上的连续张量，算子不会修改输入。

| 参数 | 类型 | 形状 | 含义 |
| --- | --- | --- | --- |
| `latent` | BF16 | [T,D] | 归一化后的压缩行，64 ≤ D ≤ 1024 |
| `positions` | INT32 或 INT64 | [T] | RoPE 行号 |
| `slots` | INT32 或 INT64 | [T] | Index-K 写入位置，-1 表示填充 |
| `cos_table`、`sin_table` | FP32 | [P,64] | 交错排列的旋转系数，P > 0 |

输出 KV 保持原形状和类型。前 D−64 个通道不变，最后 64 个通道按相邻两维做 RoPE。
旋转系数先舍入至 BF16，在 FP32 下计算后写回 BF16。
另外返回供 Index-K 使用的原精度 FP32 余弦行和正弦行 [T,64]，以及 INT64 写入位置 [T]。
超出 [0,P) 的位置取第 0 行，并将对应输出位置标为 -1。仅输入槽位为 -1 时仍按原行号查表。支持 T 为 0。
