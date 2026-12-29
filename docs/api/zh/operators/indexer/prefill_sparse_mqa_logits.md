# prefill_sparse_mqa_logits

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `deepgemm` | 不支持 | 支持 |
| `torch_native` | 不支持 | 支持 |

## 函数原型

```python
from sgl_kernel_npu.operators.indexer import prefill_sparse_mqa_logits

def prefill_sparse_mqa_logits(q, scales, weights, kv, metadata, *, impl="auto"):
    ...
```

## 功能说明

只为各查询选中的块打分。Q 和 K 表示反量化后的 MXFP4 向量。给定块大小 S 和有效的紧凑列号 j，对应的 K 行号为 `t(r, j) = blocks[r, j // S] * S + starts[r] % S + j % S`。

$$
L_{r,j} = \sum_{h=0}^{H-1} w_{r,h} \max(0, Q_{r,h} \cdot K_{t(r,j)})
$$

示例在 75 个可见的 K 中选择了 7 个完整的 8 行块和最后一个块中的 3 行。每行 64 列中有 59 个有效得分。

## 参数与返回值

所有输入张量都应连续，并位于同一张 Ascend 950 NPU 上。

| 参数 | 类型 | 形状 | 数据类型 | 默认值 | 说明与约束 |
| --- | --- | --- | --- | --- | --- |
| `q` | `torch.Tensor` | `[R, H, 64]` | `uint8` | 必填 | 每个头包含 128 个值的 MXFP4 打包查询。头数 H 为 4 的倍数，范围为 4 到 32。 |
| `scales` | `torch.Tensor` | `[R, H, 2, 2]` | `uint8` | 必填 | 每个查询头有 4 个 E8M0 缩放因子，每 32 个值共用一个。 |
| `weights` | `torch.Tensor` | `[R, H]` | `bfloat16` | 必填 | 每个查询头一个权重。调用 [fused_index_qw](fused_index_qw.md) 时设置 `native_weights=True`。 |
| `kv` | `tuple[Tensor, Tensor]` | `[N, 64], [N, 4]` | `uint8` | 必填 | [gather_mqa_pages](gather_mqa_pages.md) 返回的打包 K 和 E8M0 缩放因子，包含页尾填充。 |
| `metadata` | `object` | — | — | 必填 | 由 [prefill_sparse_mqa_logits_metadata](prefill_sparse_mqa_logits_metadata.md) 为相同的 R 个查询行和 N 行 K 生成。B 为块容量，S 为块大小。 |
| `impl` | `str` | — | — | `"auto"` | 仅限关键字参数。`"auto"` 选择 `"deepgemm"`。 |

| 返回值 | 类型 | 形状 | 数据类型 | 说明与约束 |
| --- | --- | --- | --- | --- |
| `scores` | `torch.Tensor` | `[R, B * S]` | `bfloat16` | 按候选块顺序紧凑排列的得分。有效长度只计算选中块中的可见行，末块可能不完整。 |

## deepgemm 后端

DeepGEMM 使用 16 位输出偏移，要求 `1 <= B <= 4096` 且 `B * S < 65536`。S 为 8 时 B 最大为 4096，S 为 16 时 B 最大为 4095。

依赖 DeepGEMM-Ascend 的 `fp8_fp4_sparse_mqa_logits`。将 [prepare_mqa_candidate_blocks](prepare_mqa_candidate_blocks.md) 返回的紧凑长度传给 [indexer_topk](indexer_topk.md)，再用原始请求内块号调用 [restore_mqa_indices](restore_mqa_indices.md)，将入选列号还原为逻辑 token 位置。

## torch_native 后端

在 CPU 上读取入选绝对块，跳过填充块和因果边界之外的 token。构建调度时也须使用 `impl="torch_native"`。仅用于图捕获之外的精度对比。

## 调用示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.indexer import (
    gather_mqa_pages,
    prefill_sparse_mqa_logits,
    prefill_sparse_mqa_logits_metadata,
)

cache = torch.full((4, 64 * 68), 0x22, dtype=torch.uint8, device="npu")
cache[:, 64 * 64:] = 127
pages = torch.tensor([1, 3, 1, 0], dtype=torch.int32, device="npu")
kv = gather_mqa_pages(cache, pages)
q = torch.full((2, 32, 64), 0x22, dtype=torch.uint8, device="npu")
scales = torch.full((2, 32, 2, 2), 127, dtype=torch.uint8, device="npu")
weights = torch.ones((2, 32), dtype=torch.bfloat16, device="npu")
starts = torch.tensor([0, 128], dtype=torch.int32, device="npu")
ends = starts + 75
local = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 9]], dtype=torch.int32, device="npu")
blocks = local + (starts // 8)[:, None]
plan = prefill_sparse_mqa_logits_metadata(starts, ends, kv[0].size(0), blocks, 8)
scores = prefill_sparse_mqa_logits(q, scales, weights, kv, plan, impl="deepgemm")
assert scores.shape == (2, 64)
visible = scores[:, :59]
```
