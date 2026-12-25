# restore_mqa_indices

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `tilelang` | 不支持 | 支持 |
| `triton` | 不支持 | 支持 |
| `torch_native` | 不支持 | 支持 |

## 函数原型

```python
from sgl_kernel_npu.operators.indexer import restore_mqa_indices

def restore_mqa_indices(indices, blocks, block_size, *, impl="auto"):
    ...
```

## 功能说明

将紧凑列号 j 原地映射为 `blocks[r, j // block_size] * block_size + j % block_size`。负列号、越界块列和填充块均返回 -1。

## 参数与返回值

所有张量均位于同一张 Ascend 950 NPU 上。除非另有说明，输入张量应连续。

| 参数 | 类型 | 形状 | 数据类型 | 默认值 | 说明与约束 |
| --- | --- | --- | --- | --- | --- |
| `indices` | `torch.Tensor` | `[R, K]` | `int32` | 必填 | 可写的 [indexer_topk](indexer_topk.md) 输出。列连续，各行无重叠。 |
| `blocks` | `torch.Tensor` | `[R, C]` | `int32` | 必填 | 由 [prepare_mqa_candidate_blocks](prepare_mqa_candidate_blocks.md) 生成的请求内块号，C > 0。 |
| `block_size` | `int` | — | — | 必填 | 每块的 token 数，取 8 或 16。 |
| `impl` | `str` | — | — | `"auto"` | 仅限关键字参数。`"auto"` 在 TileLang-Ascend SimdVF 可用且行步长 8 元素对齐、`C <= 4096` 时选择 `"tilelang"`，否则回退 `"triton"`。 |

| 返回值 | 类型 | 形状 | 数据类型 | 说明与约束 |
| --- | --- | --- | --- | --- |
| `indices` | `torch.Tensor` | `[R, K]` | `int32` | 写入逻辑 token 位置后的原输入张量。 |

## tilelang 后端

在行步长 8 元素对齐且 `C <= 4096` 时，使用基于 SimdVF `vgather2` 的持久化 TileLang 内核从 UB 候选块表原地还原逻辑位置。

## triton 后端

Triton 查找逻辑块号，并将逻辑位置写回原行。

## torch_native 后端

通过 PyTorch gather 和有效性掩码计算结果，复制回 `indices`。

## 调用示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.indexer import restore_mqa_indices

ids = torch.tensor([[0, 10, 18, -1]], dtype=torch.int32, device="npu")
blocks = torch.tensor([[2, 5, 9]], dtype=torch.int32, device="npu")
output = restore_mqa_indices(ids, blocks, 8, impl="auto")
assert output.data_ptr() == ids.data_ptr()
assert ids.tolist() == [[16, 42, 74, -1]]
```
