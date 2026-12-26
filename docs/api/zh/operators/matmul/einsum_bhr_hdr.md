# einsum_bhr_hdr

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `deep_gemm` | 不支持 | 支持 |
| `torch_native` | 不支持 | 支持 |

## 函数原型

```python
from sgl_kernel_npu.operators.matmul import einsum_bhr_hdr

def einsum_bhr_hdr(a, b, *, impl="auto"): ...
```

在 arch35 上，`auto` 选择 `deep_gemm`。

## 功能说明

每个注意力头独立做投影。`Y[b,h,d] = sum_r A[b,h,r] * B[h,d,r]`，沿两个输入的最后一维求和。

两个输入均为 BF16 张量，或均为 `(data, scales)`。两个数据张量均须为 FP8。FP8 使用 E4M3FN。缩放因子为 FP32 表示的 2 的整数次幂，最后一维每 32 个逻辑元素对应一个缩放因子。反量化时乘以对应的缩放因子。

## 参数

所有输入张量均须连续，位于同一张 NPU 上。

| 名称 | 类型 | 说明 |
| --- | --- | --- |
| `a` | Tensor / pair | 激活 `[B,H,R]`。 |
| `b` | Tensor / pair | 每个头的权重 `[H,D,R]`。 |
| `impl` | str | `"auto"`（默认）、`"deep_gemm"` 或 `"torch_native"`。 |

## 返回值

| 名称 | 说明 |
| --- | --- |
| `output` | BF16 `[B,H,D]` |

## deep_gemm

请从本仓库构建并安装 [sgl-deepgemm-ascend](../../../../../python/deep_gemm/operators.md)。后端在首次使用时加载该库，调用 `einsum` 或 `fp8_einsum`。

## torch_native

参考实现使用 CPU 计算，结果返回输入所在的 NPU。精度对照时显式选择此后端。

## 调用示例

```python
import torch
from sgl_kernel_npu.operators.matmul import einsum_bhr_hdr

a = torch.randn(32, 128, 512, device="npu", dtype=torch.bfloat16)
b = torch.randn(128, 128, 512, device="npu", dtype=torch.bfloat16)
y = einsum_bhr_hdr(a, b, impl="auto")
assert y.shape == (32, 128, 128)
```
