# qsa_compress_group_slots

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 支持 | 未验证 |
| `torch_native` | 支持 | 未验证 |

## 函数原型

```python
from sgl_kernel_npu.operators.indexer import qsa_compress_group_slots

qsa_compress_group_slots(keys, positions, groups, *, impl="auto")
```

`auto` 默认选择 `triton`。

## 功能说明

输入每组四个物理槽号，输出四行 key 的均值以及第一个槽的三个位置坐标。四个槽可以不相邻。

## 参数与返回值

所有张量位于同一 NPU。

| 参数 | 类型与形状 | 含义与约束 |
| --- | --- | --- |
| `keys` | BF16 [S, 128] / [S, 1, 128] | S 个单头缓存 key。 |
| `positions` | int64 [S, 3] | 每个槽的三个位置坐标。 |
| `groups` | int32/int64 [G, 4] | 每个输出 key 对应四个按 token 顺序排列的槽号，取值在 [0, S)。 |
| `impl` | str | 仅限关键字，可选 `"auto"`、`"triton"`、`"torch_native"`。 |

| 返回值 | 含义 |
| --- | --- |
| BF16 [G, 1, 128] | 每组一个 key，FP32 累加再除以四。 |
| int64 [G, 3] | 取 positions[groups[:, 0]]。 |

## triton 后端

按输入步长读取指定槽位。

## torch_native 后端

收集每组四个 key 后计算均值。

## 调用示例

```python
import torch
from sgl_kernel_npu.operators.indexer import qsa_compress_group_slots

keys = torch.randn(8, 1, 128, device="npu", dtype=torch.bfloat16)
positions = torch.arange(24, device="npu").reshape(8, 3)
slots = torch.tensor([[5, 0, 2, 7]], device="npu")
pooled, first = qsa_compress_group_slots(keys, positions, slots)
assert first.tolist() == [[15, 16, 17]]
```
