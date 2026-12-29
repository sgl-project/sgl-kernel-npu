# paged_sparse_mqa_logits_metadata

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `deepgemm` | 不支持 | 支持 |
| `torch_native` | 不支持 | 支持 |

## 函数原型

```python
from sgl_kernel_npu.operators.indexer import paged_sparse_mqa_logits_metadata

def paged_sparse_mqa_logits_metadata(lengths, pages, owners, page_size, blocks, block_size, *, impl="auto"):
    ...
```

## 功能说明

使用请求内块号和[原始查询行](prepare_paged_mqa_rows.md)构建稀疏打分调度。每行前 `min(B, ceil(length / block_size))` 个块号须可见且严格递增，其余位置为填充。

## 参数与返回值

所有张量均位于同一张 Ascend 950 NPU 上。除非另有说明，输入张量应连续。

| 参数 | 类型 | 形状 | 数据类型 | 默认值 | 说明与约束 |
| --- | --- | --- | --- | --- | --- |
| `lengths` | `torch.Tensor` | `[R, 1]` | `int32` | 必填 | 因果可见的 K 数量，每行应在 L 个页的容量内。 |
| `pages` | `torch.Tensor` | `[R, L]` | `int32` | 必填 | 物理页号，L > 0。同一请求各行的共享页号一致。 |
| `owners` | `torch.Tensor` | `[R]` | `int32` | 必填 | 请求编号。每个请求的各行须连续排列。 |
| `page_size` | `int` | — | — | 必填 | 每个物理页的槽位数，取 64 或 128。 |
| `blocks` | `torch.Tensor` | `[R, B]` | `int32` | 必填 | 来自 [prepare_mqa_candidate_blocks](prepare_mqa_candidate_blocks.md)。B > 0，须满足 `B % (page_size // block_size) == 0` 和 `B * block_size <= 16384`。 |
| `block_size` | `int` | — | — | 必填 | 每块的 token 数，取 8 或 16。 |
| `impl` | `str` | — | — | `"auto"` | 仅限关键字参数。`"auto"` 选择 `"deepgemm"`。 |

| 返回值 | 类型 | 形状 | 数据类型 | 说明与约束 |
| --- | --- | --- | --- | --- |
| `metadata` | `object` | — | — | 供 [paged_sparse_mqa_logits](paged_sparse_mqa_logits.md) 使用的调度信息。打分时使用相同后端。 |

## deepgemm 后端

DeepGEMM-Ascend 在首次打分时缓存收集的 K。查询行、页表、选块、K 内容或底层存储变化时须重新构建调度。

## torch_native 后端

保存参考打分所需的输入，以便按页直接读取。

## 调用示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.indexer import paged_sparse_mqa_logits_metadata

lengths = torch.tensor([[147], [147]], dtype=torch.int32, device="npu")
pages = torch.tensor([[1, 3, 0, 0], [1, 2, 0, 0]], dtype=torch.int32, device="npu")
owners = torch.tensor([0, 1], dtype=torch.int32, device="npu")
blocks = torch.tensor([list(range(15)) + [18]] * 2, dtype=torch.int32, device="npu")
plan = paged_sparse_mqa_logits_metadata(lengths, pages, owners, 128, blocks, 8, impl="auto")
```
