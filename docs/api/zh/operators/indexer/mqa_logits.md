# mqa_logits

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `deep_gemm` | 不支持 | 支持 |
| `torch_native` | 不支持 | 支持 |

## 函数原型

```python
from sgl_kernel_npu.operators.indexer import mqa_logits

def mqa_logits(q, kv, weights, starts, ends, block_indices=None, block_size=16, *, impl="auto"): ...
```

在 arch35 上，`auto` 选择 `deep_gemm`。

## 功能说明

每个选中键 j 的分数为 `sum_h weights[h] * relu(dot(q[h], kv[j]))`。点积经过 ReLU 后舍入为 BF16，每累加一个头再舍入为 BF16。结果按行紧凑排列，只读取每行开头与有效键对应的分数。

每个二元组包括数据和缩放因子。数据为 FP8 E4M3FN，或每个 int8 存两个 E2M1 值，低四位在前。每 32 个通道共用一个 UE8M0 字节，反量化乘 `2**(byte-127)`。相邻两个字节按 int16 读取，缩放张量保留前面的维度，末维为 D/64。

## 参数

所有输入张量均须连续，位于同一张 NPU 上。

| 名称 | 类型 | 说明 |
| --- | --- | --- |
| `q` | pair | 逻辑形状 `[T,H,D]`，D 为 64 或 128。H 为 4 的倍数，范围为 4 到 64。稀疏模式要求 D 为 128，H ≤ 32。 |
| `kv` | pair | 逻辑形状 `[L,D]`，键与 q 采用相同格式。 |
| `weights` | BF16 Tensor | `[T,H]` 各头权重。 |
| `starts, ends` | int32 Tensors | 均为 `[T]`，每行满足 `0 ≤ start ≤ end ≤ L`，左闭右开。 |
| `block_indices` | int32 Tensor / None | 默认 `None` 读取整个区间。传入 `[T,C]` 时，1 ≤ C ≤ 4096。令 B 为块大小，前 `min(C, ceil((end-start)/B))` 个编号须严格递增。编号 i 的起点为 `i*B + start%B`，必须位于区间内。末块截断至 end。 |
| `block_size` | int | 8 或 16，默认 16，仅稀疏模式使用。 |
| `impl` | str | `"auto"`（默认）、`"deep_gemm"` 或 `"torch_native"`。 |

## 返回值

| 名称 | 说明 |
| --- | --- |
| `output` | BF16 `[T,L]` 或按块顺序排列的 `[T,C*B]`。未使用的列无定义，行间可能有填充。 |

## deep_gemm

请从本仓库构建并安装 [sgl-deepgemm-ascend](../../../../../python/deep_gemm/operators.md)。后端在首次使用时加载该库，调用 `fp8_fp4_mqa_logits` 或 `fp8_fp4_sparse_mqa_logits`。

## torch_native

参考实现使用 CPU 计算，结果返回输入所在的 NPU。精度对照时显式选择此后端。

## 调用示例

```python
import torch
from sgl_kernel_npu.operators.indexer import mqa_logits

def mx(shape):
    data = torch.randn(shape).to(torch.float8_e4m3fn).npu()
    scales = torch.full((*shape[:-1], 4), 127, dtype=torch.uint8)
    return data, scales.view(torch.int16).npu()

q, kv = mx((128, 8, 128)), mx((4096, 128))
w = torch.ones(128, 8, dtype=torch.bfloat16, device="npu")
start = torch.zeros(128, device="npu", dtype=torch.int32)
end = torch.full_like(start, 4096)
y = mqa_logits(q, kv, w, start, end, impl="auto")
blocks = torch.arange(0, 256, 2, device="npu", dtype=torch.int32).repeat(128, 1)
z = mqa_logits(q, kv, w, start, end, blocks, 16)
assert y.shape == (128, 4096) and z.shape == (128, 2048)
```
