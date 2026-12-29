# engram_offload_encode

在 Ascend 950（ARCH35）上，`impl="auto"` 选择 `triton`，使用 `impl="torch_native"` 对照。所有张量须位于同一张 NPU 上，输出缓冲区须独立。

```python
from sgl_kernel_npu.operators.embedding import engram_offload_encode

engram_offload_encode(
    ids, owners, out, count_ptr, table_rows=1009, rows_per_slot=9000, block_off=123
)
```

在 Engram 主机端查表前，把逻辑 ID 除以 `table_rows` 得到分块号和余数。
使用分块号或 `owners` 映射后的 rank 计算 `rank * rows_per_slot + block_off + 余数`。
负 ID 或超出映射表范围的分块号写为 0。调用方保证 rank 有效且结果不超出 int64。

| 参数 | 约束 |
| --- | --- |
| ids | int64 [T, C]，支持非连续分层切片 |
| owners | 连续的 int64 rank 向量，传 `None` 表示直接使用分块号 |
| out | 连续 int64 [capacity]，容量至少为 T×C |
| count_ptr | int32 [1]，写入 T×C，空输入写入 0 |
| table_rows | 每个分块的行数，必须大于 0 |
| rows_per_slot | 每个 rank 的条目数，至少为 table_rows |
| block_off | 非负条目偏移，block_off + table_rows ≤ rows_per_slot |

返回 `None`。按行写入前 T×C 个条目，保留缓冲区尾部。T×C 必须在 int32 范围内。
