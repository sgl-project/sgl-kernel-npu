# paged_sparse_mqa_logits

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `deepgemm` | 不支持 | 支持 |
| `torch_native` | 不支持 | 支持 |

## 函数原型

```python
from sgl_kernel_npu.operators.indexer import paged_sparse_mqa_logits

def paged_sparse_mqa_logits(q, scales, weights, cache, metadata, *, impl="auto"):
    ...
```

## 功能说明

对 MXFP4 数据反量化后，计算 `sum_h weights[r,h] * max(0, dot(Q[r,h], K[t]))`。输出按入选块紧凑排列。列 j 对应逻辑位置 `blocks[r, j // block_size] * block_size + j % block_size`。

## 参数与返回值

所有张量均位于同一张 Ascend 950 NPU 上。除非另有说明，输入张量应连续。

| 参数 | 类型 | 形状 | 数据类型 | 默认值 | 说明与约束 |
| --- | --- | --- | --- | --- | --- |
| `q` | `torch.Tensor` | `[R, H, 64]` | `uint8` | 必填 | 每个头的 128 个 E2M1 查询值打包为 64 字节。DeepSeek V4.1 使用 H = 32。 |
| `scales` | `torch.Tensor` | `[R, H, 2, 2]` | `uint8` | 必填 | 每个头有四个 E8M0 指数，每 32 个值共用一个。 |
| `weights` | `torch.Tensor` | `[R, H]` | `bfloat16` | 必填 | 调用 [fused_index_qw](fused_index_qw.md) 时设 `native_weights=True`。 |
| `cache` | `torch.Tensor` | `[P, S * 68]` | `uint8` | 必填 | 每个物理页先放 S 行打包的 K，再放 S 行缩放因子。C1 的 S 为 128，C2 为 64。被引用的页号必须在 `[0, P)` 内。 |
| `metadata` | `object` | — | — | 必填 | 由相同后端的 [paged_sparse_mqa_logits_metadata](paged_sparse_mqa_logits_metadata.md) 生成。S 与 page_size 一致。须满足 `B % (page_size // block_size) == 0` 和 `B * block_size <= 16384`。 |
| `impl` | `str` | — | — | `"auto"` | 仅限关键字参数。`"auto"` 选择 `"deepgemm"`。 |

| 返回值 | 类型 | 形状 | 数据类型 | 说明与约束 |
| --- | --- | --- | --- | --- |
| `scores` | `torch.Tensor` | `[R, B * block_size]` | `bfloat16` | 仅紧凑长度内的分数有效，末块可以不满。 |

## deepgemm 后端

仅在 K 缓存保持不变时复用 DeepGEMM-Ascend 稀疏调度。将紧凑长度传给 [indexer_topk](indexer_topk.md)，用 [restore_mqa_indices](restore_mqa_indices.md) 还原入选列号。

## torch_native 后端

读取引用的物理页并在 CPU 上计算分数。点积和每次按头累加均舍入为 BF16。仅用于图捕获之外的精度对比。

## 调用示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.indexer import paged_sparse_mqa_logits_metadata, paged_sparse_mqa_logits

lengths = torch.tensor([[147], [147]], dtype=torch.int32, device="npu")
pages = torch.tensor([[1, 3, 0, 0], [1, 2, 0, 0]], dtype=torch.int32, device="npu")
owners = torch.tensor([0, 1], dtype=torch.int32, device="npu")
blocks = torch.tensor([list(range(15)) + [18]] * 2, dtype=torch.int32, device="npu")
plan = paged_sparse_mqa_logits_metadata(lengths, pages, owners, 128, blocks, 8)
cache = torch.full((4, 128 * 68), 0x22, dtype=torch.uint8, device="npu")
cache[:, 128 * 64:] = 127
q = torch.full((2, 32, 64), 0x22, dtype=torch.uint8, device="npu")
scales = torch.full((2, 32, 2, 2), 127, dtype=torch.uint8, device="npu")
weights = torch.ones((2, 32), dtype=torch.bfloat16, device="npu")
scores = paged_sparse_mqa_logits(q, scales, weights, cache, plan, impl="auto")
assert scores.shape == (2, 128)
visible = scores[:, :123]
```
