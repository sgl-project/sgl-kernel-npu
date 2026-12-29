# prepare_hif8_qsmla

## 硬件支持

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| triton | 未验证 | 支持 |
| torch_native | 未验证 | 支持 |

## 接口

`auto` 选择 `triton`。

```python
from sgl_kernel_npu.operators.attention import prepare_hif8_qsmla

def prepare_hif8_qsmla(
    indices, query_ends, cu_q, used_q, lengths, empty_rows, *, impl="auto",
): ...
```

## 功能说明

为固定宽度的 Decode 或 MTP 批次准备长度信息。所有张量需连续且位于同一张 NPU 上，T 为 B 的正整数倍。

## 参数

| 参数 | 类型与形状 | 说明 |
| --- | --- | --- |
| `indices` | int32 [T, 1, K] | KPool 索引，1 ≤ K ≤ 4096，负值为填充。 |
| `query_ends` | int32/int64 [B] | 实际有效查询长度的前缀和。 |
| `cu_q` | int32 [B+1] | 输出物理偏移，步长为 T/B，包含填充。 |
| `used_q` | int32 [B] | 输出每个请求的有效查询数。 |
| `lengths` | int32 [T, 1] | 输出每行有效索引数，填充行为零。 |
| `empty_rows` | bool [T, 1, 1] | 输出空行标记。 |

## 返回值

| 名称 | 说明 |
| --- | --- |
| `None` | 原地写入四个输出缓冲区。 |

## triton

一次计算偏移、有效长度和空行标记。

## torch_native

用 PyTorch 分步计算，供精度对比。

## 示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.attention import prepare_hif8_qsmla

with torch.device("npu"):
    ids = torch.tensor([[[0, 1, -1]], [[0, -1, -1]]], dtype=torch.int32)
    ends = torch.tensor([1, 1], dtype=torch.int64)
    cu = torch.empty(3, dtype=torch.int32)
    used = torch.empty(2, dtype=torch.int32)
    lengths = torch.empty((2, 1), dtype=torch.int32)
    empty = torch.empty((2, 1, 1), dtype=torch.bool)
    prepare_hif8_qsmla(ids, ends, cu, used, lengths, empty, impl="auto")
    assert lengths.tolist() == [[2], [0]]
```
