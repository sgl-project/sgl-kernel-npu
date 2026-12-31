# prepare_paged_mqa_rows

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 不支持 | 支持 |
| `torch_native` | 不支持 | 支持 |

## 函数原型

```python
from sgl_kernel_npu.operators.indexer import prepare_paged_mqa_rows

def prepare_paged_mqa_rows(final_lens, cu_query_lens, page_table, rows, compress_ratio, *, impl="auto"):
    ...
```

## 功能说明

为解码或多 token 校验展开查询行。从请求最终长度中减去当前行之后的查询数，将结果截断到非负数，再除以压缩比并向下取整。填充行的请求编号为 B，长度和页号均为零。

## 参数与返回值

所有张量均位于同一张 Ascend 950 NPU 上。除非另有说明，输入张量应连续。

| 参数 | 类型 | 形状 | 数据类型 | 默认值 | 说明与约束 |
| --- | --- | --- | --- | --- | --- |
| `final_lens` | `torch.Tensor` | `[B]` | `int32, int64` | 必填 | 压缩前各请求的最终 KV 长度。 |
| `cu_query_lens` | `torch.Tensor` | `[B + 1]` | `int32, int64` | 必填 | 以零开头的非递减查询偏移。空请求的相邻偏移相同。 |
| `page_table` | `torch.Tensor` | `[B, L]` | `int32, int64` | 必填 | 每个请求的物理页表。允许多余行及非连续列。 |
| `rows` | `int` | — | — | 必填 | 输出行数 R，至少等于最后一个查询偏移。 |
| `compress_ratio` | `int` | — | — | 必填 | 每个压缩 K 对应的 token 数，取 1 或 2。 |
| `impl` | `str` | — | — | `"auto"` | 仅限关键字参数。`"auto"` 选择 `"triton"`。 |

| 返回值 | 类型 | 形状 | 数据类型 | 说明与约束 |
| --- | --- | --- | --- | --- |
| `lengths` | `torch.Tensor` | `[R, 1]` | `int32` | 每行可见的压缩 K 数量。 |
| `owners` | `torch.Tensor` | `[R]` | `int32` | 从零开始的请求编号。 |
| `pages` | `torch.Tensor` | `[R, L]` | `int32` | 展开到各查询行的页表。 |

## triton 后端

Triton 为每行定位请求并复制页号。构建[稠密调度信息](paged_mqa_logits_metadata.md)时按 `lengths, pages, owners` 的顺序传参。

## torch_native 后端

用 `torch.searchsorted` 查找请求，再读取补齐后的页表。

## 调用示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.indexer import prepare_paged_mqa_rows

final = torch.tensor([8, 12, 6], dtype=torch.int32, device="npu")
cu = torch.tensor([0, 2, 2, 4], dtype=torch.int32, device="npu")
table = torch.tensor([[2], [3], [5]], dtype=torch.int32, device="npu")
lengths, owners, pages = prepare_paged_mqa_rows(final, cu, table, 5, 2, impl="auto")
assert lengths.flatten().tolist() == [3, 4, 2, 3, 0]
assert owners.tolist() == [0, 0, 2, 2, 3]
```
