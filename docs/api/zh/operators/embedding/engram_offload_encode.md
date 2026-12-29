# engram_offload_encode

## 芯片支持

| 实现 | arch22 | arch35 (Ascend 950) |
| --- | --- | --- |
| `triton` | 不支持 | 已注册，待实机验证 |
| `torch_native` | 不支持 | 已注册，待实机验证 |

## 函数原型

默认的 `impl="auto"` 与 `impl="triton"` 使用同一个入口，不会自动回退到 `torch_native`。

```python
from sgl_kernel_npu.operators.embedding import engram_offload_encode

def engram_offload_encode(
    ids, owners, out, count_ptr, *, table_rows, rows_per_slot, block_off, impl="auto"
):
    ...
```

## 功能说明

在读取主机上的 Engram 表之前，将当前层的逻辑 ID 转换为条目编号。对非负 ID `i`，令 `q, r = divmod(i, table_rows)`。直接映射时 `rank = q`，指定映射表时 `rank = owners[q]`。按行优先顺序写入 `rank * rows_per_slot + block_off + r`。

负 ID 或超出显式映射表范围的分块写入条目 0。传入 `owners=None` 时，调用方须保证所有非负分块号都是有效 rank。调用方还须保证映射后的 rank 有效且结果在 int64 范围内。

## 参数与返回值

所有张量须位于同一张 NPU 上。各输出缓冲区须与输入及其他输出互不重叠。支持 `T=0`。

| 参数 | 类型及形状 | 默认值 | 说明与约束 |
| --- | --- | --- | --- |
| `ids` | int64 `[T, C]` | 必填 | 逻辑 ID，支持非连续分层切片。`T*C` 须在 int32 范围内。 |
| `owners` | int64 `[N]` 或 `None` | 必填 | 连续、非空的分块到 rank 的映射表。传 `None` 表示直接映射。 |
| `out` | int64 `[capacity]` | 必填 | 连续输出，`capacity >= T*C`。 |
| `count_ptr` | int32 `[1]` | 必填 | 写入 `T*C`，包含无效 ID。 |
| `table_rows` | `int` | 必填 | 每个分块的行数，须为正数。 |
| `rows_per_slot` | `int` | 必填 | 每个 rank 的条目数，至少为 `table_rows`。 |
| `block_off` | `int` | 必填 | 槽内偏移，单位为条目。`0 <= block_off <= rows_per_slot - table_rows`。 |
| `impl` | `str` | `"auto"` | 仅限关键字，可选 `"auto"`, `"triton"` 或 `"torch_native"`. |

| 返回值 | 类型 | 说明 |
| --- | --- | --- |
| `None` | `NoneType` | 原地更新 `out[:T*C]` 和 `count_ptr`，保留未使用的尾部。 |

## triton 后端

按 `ids` 的两个步长读取数据，在一次内核启动中完成 rank 映射、条目写入和计数更新。输入为空时仅将计数清零。

## torch_native 后端

将 ID 展平，使用 PyTorch 计算商、余数并按有效掩码查询映射表，用于精度对照。

## 调用示例

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.embedding import engram_offload_encode

ids = torch.tensor([[0, 4, -1, 8]], dtype=torch.int64, device="npu")
owners = torch.tensor([2, 0], dtype=torch.int64, device="npu")
out = torch.full((5,), -1, dtype=torch.int64, device="npu")
count = torch.zeros(1, dtype=torch.int32, device="npu")
engram_offload_encode(
    ids, owners, out, count, table_rows=4, rows_per_slot=16, block_off=3, impl="auto"
)
assert out.tolist() == [35, 3, 0, 0, -1]
assert count.item() == 4
```
