# paged_mqa_logits

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `deep_gemm` | 不支持 | 支持 |
| `torch_native` | 不支持 | 支持 |

## 函数原型

```python
from sgl_kernel_npu.operators.indexer import paged_mqa_logits

def paged_mqa_logits(q, kv_cache, weights, context_lens, block_table, request_ids, *, impl="auto"): ...
```

在 arch35 上，`auto` 选择 `deep_gemm`。

## 功能说明

按页表指定的逻辑顺序读取键。每个键的分数为 `sum_h weights[h] * relu(dot(q[h], key))`，ReLU 后和每次按头累加后均舍入为 BF16。调用方保证设备上的长度和页号有效。

每个二元组包括数据和缩放因子。数据为 FP8 E4M3FN，或每个 int8 存两个 E2M1 值，低四位在前。每 32 个通道共用一个 UE8M0 字节，反量化乘 `2**(byte-127)`。相邻两个字节按 int16 读取，缩放张量保留前面的维度，末维为 D/64。

## 参数

所有输入张量均须连续，位于同一张 NPU 上。

| 名称 | 类型 | 说明 |
| --- | --- | --- |
| `q` | pair | 逻辑形状 `[T,1,H,D]`，D 为 64 或 128，H 为 4 的倍数，范围为 4 到 64。 |
| `kv_cache` | uint8 Tensor | `[P,S,1,W+D/32]`，S 为 64 或 128。每页先存全部 S 行键，再存全部缩放因子。每行键占 W 字节，FP8 为 D，FP4 为 D/2。 |
| `weights` | BF16 Tensor | `[T,H]` 各头权重。 |
| `context_lens` | int32 Tensor | `[T,1]`，每个查询的有效键数在 `[0,N*S]` 内。调度器按每个请求最后一个查询的长度分配任务，因此该长度必须是本请求中最大的。 |
| `block_table` | int32 Tensor | `[T,N]`，逻辑页到物理页的映射，物理页编号在 `[0,P)` 内。 |
| `request_ids` | int32 Tensor | `[T]`，同一请求的查询连续排列，共用请求编号和页映射。 |
| `impl` | str | `"auto"`（默认）、`"deep_gemm"` 或 `"torch_native"`。 |

## 返回值

| 名称 | 说明 |
| --- | --- |
| `output` | BF16 `[T,N*S]`。第 i 行只读取前 `context_lens[i,0]` 列，行间可能有填充。 |

## deep_gemm

请从本仓库构建并安装 [sgl-deepgemm-ascend](../../../../../python/deep_gemm/operators.md)。后端在首次使用时加载该库，调用 `fp8_fp4_paged_mqa_logits`。

## torch_native

参考实现使用 CPU 计算，结果返回输入所在的 NPU。精度对照时显式选择此后端。

## 调用示例

```python
import torch
from sgl_kernel_npu.operators.indexer import paged_mqa_logits

q = torch.randn(4, 1, 8, 128).to(torch.float8_e4m3fn).npu()
sf = torch.full((4, 1, 8, 4), 127, dtype=torch.uint8).view(torch.int16).npu()
data = torch.randn(2, 128, 128).to(q.dtype).view(torch.uint8)
scales = torch.full((2, 128, 4), 127, dtype=torch.uint8)
cache = torch.cat((data.flatten(1), scales.flatten(1)), 1).view(2, 128, 1, 132).npu()
w = torch.ones(4, 8, device="npu", dtype=torch.bfloat16)
lengths = torch.full((4, 1), 256, device="npu", dtype=torch.int32)
table = torch.tensor([[1, 0]] * 4, device="npu", dtype=torch.int32)
ids = torch.arange(4, device="npu", dtype=torch.int32)
y = paged_mqa_logits((q, sf), cache, w, lengths, table, ids, impl="auto")
assert y.shape == (4, 256)
```
