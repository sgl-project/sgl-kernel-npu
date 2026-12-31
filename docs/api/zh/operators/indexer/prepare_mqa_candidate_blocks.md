# prepare_mqa_candidate_blocks

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 不支持 | 支持 |
| `torch_native` | 不支持 | 支持 |

## 函数原型

```python
from sgl_kernel_npu.operators.indexer import prepare_mqa_candidate_blocks

def prepare_mqa_candidate_blocks(candidates, counts, lengths, block_size, *, impl="auto"):
    ...
```

## 功能说明

将已排序的请求内候选块号用 `INT32_MAX` 补齐，统计紧凑排列下的有效 token 数。只有最后一个可见块可能不满。

## 参数与返回值

所有张量均位于同一张 Ascend 950 NPU 上。除非另有说明，输入张量应连续。

| 参数 | 类型 | 形状 | 数据类型 | 默认值 | 说明与约束 |
| --- | --- | --- | --- | --- | --- |
| `candidates` | `torch.Tensor` | `[R, C]` | `int32` | 必填 | C > 0。各行有效前缀为严格递增的可见块号，允许非连续输入。 |
| `counts` | `torch.Tensor` | `[R]` | `int32` | 必填 | 有效前缀长度在 `[0, C]` 内，允许非连续输入。 |
| `lengths` | `torch.Tensor` | `[R]` | `int32` | 必填 | 选块前每行因果可见的 token 数。 |
| `block_size` | `int` | — | — | 必填 | 每块的 token 数，取 8 或 16。 |
| `impl` | `str` | — | — | `"auto"` | 仅限关键字参数。`"auto"` 选择 `"triton"`。 |

| 返回值 | 类型 | 形状 | 数据类型 | 说明与约束 |
| --- | --- | --- | --- | --- |
| `blocks` | `torch.Tensor` | `[R, C]` | `int32` | 连续存储且已补齐的逻辑块号。 |
| `compact_lens` | `torch.Tensor` | `[R]` | `int32` | 传给 [indexer_topk](indexer_topk.md) 的有效分数个数。 |

## triton 后端

Triton 检查最后一个入选块是否包含因果边界，并扣除该块中不可见的 token 数。

## torch_native 后端

使用 PyTorch 对各入选块的可见宽度求和。

## 调用示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.indexer import prepare_mqa_candidate_blocks

candidates = torch.tensor([[2, 5, 9], [1, -1, -1]], dtype=torch.int32, device="npu")
counts = torch.tensor([3, 1], dtype=torch.int32, device="npu")
lengths = torch.tensor([75, 16], dtype=torch.int32, device="npu")
blocks, compact_lens = prepare_mqa_candidate_blocks(candidates, counts, lengths, 8, impl="auto")
assert compact_lens.tolist() == [19, 8]
assert blocks[1, 1].item() == torch.iinfo(torch.int32).max
```
