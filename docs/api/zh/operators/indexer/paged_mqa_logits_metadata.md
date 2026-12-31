# paged_mqa_logits_metadata

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `deepgemm` | 不支持 | 支持 |
| `torch_native` | 不支持 | 支持 |

## 函数原型

```python
from sgl_kernel_npu.operators.indexer import paged_mqa_logits_metadata

def paged_mqa_logits_metadata(lengths, pages, owners, num_heads, *, impl="auto"):
    ...
```

## 功能说明

使用 [prepare_paged_mqa_rows](prepare_paged_mqa_rows.md) 的输出构建稠密调度，传参时将页表放在请求编号前。仅当行映射、长度和头数均未改变时可复用。

## 参数与返回值

所有张量均位于同一张 Ascend 950 NPU 上。除非另有说明，输入张量应连续。

| 参数 | 类型 | 形状 | 数据类型 | 默认值 | 说明与约束 |
| --- | --- | --- | --- | --- | --- |
| `lengths` | `torch.Tensor` | `[R, 1]` | `int32` | 必填 | 因果可见的 K 数量，每行应在 L 个页的容量内。 |
| `pages` | `torch.Tensor` | `[R, L]` | `int32` | 必填 | 物理页号，L > 0。同一请求各行的共享页号一致。 |
| `owners` | `torch.Tensor` | `[R]` | `int32` | 必填 | 请求编号。每个请求的各行须连续排列。 |
| `num_heads` | `int` | — | — | 必填 | 查询头数 H，DeepSeek V4.1 取 32。 |
| `impl` | `str` | — | — | `"auto"` | 仅限关键字参数。`"auto"` 选择 `"deepgemm"`。 |

| 返回值 | 类型 | 形状 | 数据类型 | 说明与约束 |
| --- | --- | --- | --- | --- |
| `metadata` | `object` | — | — | 供 [paged_mqa_logits](paged_mqa_logits.md) 使用的调度信息。打分时使用相同后端。 |

## deepgemm 后端

DeepGEMM-Ascend 根据长度、头数和请求编号分配任务。复用期间应保留输入张量且不修改其内容。

## torch_native 后端

保存参考打分所需的输入，以便按页直接读取。

## 调用示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.indexer import paged_mqa_logits_metadata

lengths = torch.tensor([[147], [147]], dtype=torch.int32, device="npu")
pages = torch.tensor([[1, 3, 0, 0], [1, 2, 0, 0]], dtype=torch.int32, device="npu")
owners = torch.tensor([0, 1], dtype=torch.int32, device="npu")
plan = paged_mqa_logits_metadata(lengths, pages, owners, 32, impl="auto")
```
