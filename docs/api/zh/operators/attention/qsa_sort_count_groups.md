# qsa_sort_count_groups

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 支持 | 未验证 |
| `torch_native` | 支持 | 未验证 |

## 函数原型

```python
from sgl_kernel_npu.operators.attention import qsa_sort_count_groups

qsa_sort_count_groups(indices, *, impl="auto")
```

`auto` 默认选择 `triton`。

## 功能说明

为稀疏注意力整理每个 query 的 512 个块号。有效块号升序排列，返回有效个数，剩余列填入 16777215。重复项分别计数。

## 参数与返回值

所有张量位于同一 NPU。

| 参数 | 类型与形状 | 含义与约束 |
| --- | --- | --- |
| `indices` | int32 [T, 512] | 连续。负数表示补齐。供 GBSA 使用时，有效块号须互异且小于 16777215。 |
| `impl` | str | 仅限关键字，可选 `"auto"`、`"triton"`、`"torch_native"`。 |

| 返回值 | 含义 |
| --- | --- |
| int32 [1, T, 512] | 排序并补齐的块号，首维为单个头。 |
| int32 [1, T] | 每行输入中非负块号的个数。 |

## triton 后端

一次调用内完成排序和计数。

## torch_native 后端

用 PyTorch 排序并按行求和。

## 调用示例

```python
import torch
from sgl_kernel_npu.operators.attention import qsa_sort_count_groups

ids = torch.full((1, 512), -1, device="npu", dtype=torch.int32)
ids[0, :2] = ids.new_tensor([8, 2])
blocks, counts = qsa_sort_count_groups(ids)
assert blocks[0, 0, :3].tolist() == [2, 8, 16777215]
assert counts.item() == 2
```
