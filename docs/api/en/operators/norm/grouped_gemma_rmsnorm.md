# grouped_gemma_rmsnorm

## Hardware support

| impl | arch22 | arch35 |
| --- | --- | --- |
| `tilelang` | Unsupported | Supported |
| `triton` | Supported | Supported |
| `auto` | Supported | Supported |
| `torch_native` | Supported | Supported |

## Signature

`auto` → `tilelang` on `arch35` when `tilelang` is installed and `group_size` is a multiple of 64 in `[64, 16384]`, otherwise `triton`.

```python
from sgl_kernel_npu.operators.norm import grouped_gemma_rmsnorm

def grouped_gemma_rmsnorm(x, weight, group_size, eps, *, impl="auto"):
    ...
```

## Description

Grouped Gemma RMSNorm for arbitrary contiguous BF16 `x[R, G*D]`, `weight[G*D]`, positive integer `group_size = D` dividing `x.shape[1]`, and finite positive `eps`. Each group has independent statistics and weights. Returns BF16 shaped as `x`.

All tensors are on the same NPU. Inputs are not modified; zero rows return empty output.

Each group computes `x * rsqrt(mean(x*x) + eps) * (1 + weight)` with FP32 statistics and scaling, then rounds to BF16.

## Parameters and return value

| Parameter | Type | Shape / dtype | Default | Constraints |
| --- | --- | --- | --- | --- |
| `x` | Tensor | [R, G*D], BF16 | required | Contiguous NPU input; width divisible by `group_size`. |
| `weight` | Tensor | [G*D], BF16 | required | Contiguous on `x.device`; add 1 in FP32. |
| `group_size` | int | — | required | Positive integer `D` dividing `x.shape[1]`. |
| `eps` | float | — | required | Finite and positive. |
| `impl` | str | — | "auto" | Keyword-only: `auto`, `tilelang`, `triton`, `torch_native`. |

| Return | Type | Shape | Dtype | Device / layout |
| --- | --- | --- | --- | --- |
| `output` | Tensor | `x.shape` | BF16 | Input device; contiguous, newly allocated. |

## tilelang

Available on `arch35` when TileLang-Ascend (CANN 9.2+) is installed, `x`/`weight` are contiguous BF16, and `group_size` is a multiple of 64 in `[64, 16384]`. Runs a single-pass AIV SimdVF kernel. Explicit `impl="tilelang"` raises `ValueError` on unsupported shapes.

## triton

Checks input metadata before launch. Supports arbitrary positive `(G, D)`, graph capture, and replay after in-place input updates.

## torch_native

Independent CPU FP64 reference; returns results to the input device. Use outside graph capture. Select explicitly with `impl="torch_native"`.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.norm import grouped_gemma_rmsnorm

x = torch.randn(1, 8192, device="npu", dtype=torch.bfloat16)
weight = torch.zeros(8192, device="npu", dtype=x.dtype)
y = grouped_gemma_rmsnorm(x, weight, 2048, 1e-6, impl="auto")
```
