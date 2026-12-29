# prefill_sparse_mqa_logits_metadata

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `deepgemm` | 不支持 | 支持 |
| `torch_native` | 不支持 | 支持 |

## 函数原型

```python
from sgl_kernel_npu.operators.indexer import prefill_sparse_mqa_logits_metadata

def prefill_sparse_mqa_logits_metadata(starts, ends, num_keys, blocks, block_size, *, impl="auto"):
    ...
```

## 功能说明

为 [prefill_sparse_mqa_logits](prefill_sparse_mqa_logits.md) 生成调度信息。设可见长度 `L = ends[r] - starts[r]`，块大小为 S。每行前 `min(B, ceil(L / S))` 个块号必须严格递增且在可见范围内，其余位置为填充。

传入收集后缓冲区中的绝对块号。对每个有效的请求内块号加上 `starts[r] // S`，保留原始块号供 [restore_mqa_indices](restore_mqa_indices.md) 使用。示例中，第二个请求的局部块 9 对应绝对块 25。由于结束偏移不包含在内，该块只有第 200 到 202 行有效。

## 参数与返回值

所有输入张量都应连续，并位于同一张 Ascend 950 NPU 上。

| 参数 | 类型 | 形状 | 数据类型 | 默认值 | 说明与约束 |
| --- | --- | --- | --- | --- | --- |
| `starts` | `torch.Tensor` | `[R]` | `int32` | 必填 | 每个查询行在收集后的 K 中的起始偏移，包含该位置。 |
| `ends` | `torch.Tensor` | `[R]` | `int32` | 必填 | 结束偏移，不包含该位置。每行满足 `0 <= starts[r] <= ends[r] <= N`。 |
| `num_keys` | `int` | — | — | 必填 | 收集后的 K 总行数 N，包含页尾填充。传入 `kv[0].size(0)`。N 和 R 均为正整数，且在有符号 INT32 范围内。 |
| `blocks` | `torch.Tensor` | `[R, B]` | `int32` | 必填 | R 个查询行对应的绝对块号，`1 <= B <= 4096` 且 `B * S < 65536`。 |
| `block_size` | `int` | — | — | 必填 | 每块的 K 数量 S，取 8 或 16。 |
| `impl` | `str` | — | — | `"auto"` | 仅限关键字参数。`"auto"` 选择 `"deepgemm"`。 |

| 返回值 | 类型 | 形状 | 数据类型 | 说明与约束 |
| --- | --- | --- | --- | --- |
| `metadata` | `object` | — | — | 包含调度张量、块容量 B 和块大小 S 的对象。直接传给稀疏打分接口。 |

## deepgemm 后端

DeepGEMM 使用 16 位输出偏移，要求 `1 <= B <= 4096` 且 `B * S < 65536`。S 为 8 时 B 最大为 4096，S 为 16 时 B 最大为 4095。

依赖 DeepGEMM-Ascend 的 `get_sparse_mqa_logits_metadata`。当各层的查询行边界、K 总行数、候选块、块大小及启用的核心数一致时，可以复用调度信息。任一条件变化时需重新生成。

## torch_native 后端

保存各行边界和绝对块号，供参考打分使用。构建调度和打分时须使用相同后端。

## 调用示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.indexer import prefill_sparse_mqa_logits_metadata

starts = torch.tensor([0, 128], dtype=torch.int32, device="npu")
ends = starts + 75
local = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 9]], dtype=torch.int32, device="npu")
blocks = local + (starts // 8)[:, None]
plan = prefill_sparse_mqa_logits_metadata(
    starts, ends, num_keys=256, blocks=blocks, block_size=8, impl="auto"
)
```
