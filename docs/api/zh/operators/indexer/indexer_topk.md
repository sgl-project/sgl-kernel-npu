# indexer_topk

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `deepselect` | 不支持 | 支持 |
| `torch_native` | 不支持 | 支持 |

## 函数原型

```python
from sgl_kernel_npu.operators.indexer import indexer_topk

def indexer_topk(logits, lengths, k, *, impl="auto"):
    ...
```

## 功能说明

在每行有效前缀内选取分数最高的 k 列，按列号升序返回。截断处若有同分项，可返回其中任意合法组合。稀疏打分应传入紧凑长度。

## 参数与返回值

所有张量均位于同一张 Ascend 950 NPU 上。除非另有说明，输入张量应连续。

| 参数 | 类型 | 形状 | 数据类型 | 默认值 | 说明与约束 |
| --- | --- | --- | --- | --- | --- |
| `logits` | `torch.Tensor` | `[R, W]` | `bfloat16` | 必填 | 列连续，行步长满足 DeepSelect 对齐要求。 |
| `lengths` | `torch.Tensor` | `[R]` | `int32` | 必填 | 各行有效列数，取值为 `[0, W]`。 |
| `k` | `int` | — | — | 必填 | 输出宽度为正数。输入非空时要求 `min(k, W) <= 4096`。 |
| `impl` | `str` | — | — | `"auto"` | 仅限关键字参数。`"auto"` 选择 `"deepselect"`。 |

| 返回值 | 类型 | 形状 | 数据类型 | 说明与约束 |
| --- | --- | --- | --- | --- |
| `indices` | `torch.Tensor` | `[R, k]` | `int32` | 入选列号，缺少的列以 -1 补齐，包括 k 大于 W 的情况。 |

## deepselect 后端

调用 DeepSelect 时设置 `sorted_index=True`，实际选择宽度为 `min(k, W)`。输入为空时结果全部填 -1。

## torch_native 后端

在 CPU 上对每行有效前缀执行 PyTorch Top-K，将排序后的列号复制回 NPU。

## 调用示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.indexer import indexer_topk

scores = torch.zeros(2, 512, device="npu", dtype=torch.bfloat16)
scores[:, 1] = 3
scores[:, 4] = 5
lengths = torch.tensor([5, 1], device="npu", dtype=torch.int32)
ids = indexer_topk(scores, lengths, 2, impl="auto")
assert ids.tolist() == [[1, 4], [0, -1]]
```
