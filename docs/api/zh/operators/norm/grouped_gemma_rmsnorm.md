# grouped_gemma_rmsnorm

## 硬件支持

| impl | arch22 | arch35 |
| --- | --- | --- |
| `tilelang` | 不支持 | 支持 |
| `triton` | 支持 | 支持 |
| `auto` | 支持 | 支持 |
| `torch_native` | 支持 | 支持 |

## 签名

`auto` → 在 `arch35` 且已安装 `tilelang`、并且 `group_size` 为 `[64, 16384]` 范围内的 64 倍数时选择 `tilelang`，否则选择 `triton`。

```python
from sgl_kernel_npu.operators.norm import grouped_gemma_rmsnorm

def grouped_gemma_rmsnorm(x, weight, group_size, eps, *, impl="auto"):
    ...
```

## 说明

通用分组 Gemma RMSNorm：支持任意连续 BF16 `x[R, G*D]`、`weight[G*D]`，其中正整数 `group_size = D` 整除 `x.shape[1]`，`eps` 为有限正数。每组独立计算均方并乘以 FP32 `(1 + weight)`，输出 BF16。

所有张量位于同一 NPU，输入不修改；零行返回空输出。

每组计算 `x * rsqrt(mean(x*x) + eps) * (1 + weight)`，统计量和缩放为 FP32，最后舍入到 BF16。

## 参数与返回值

| 参数 | 类型 | 形状 / 类型 | 默认值 | 约束 |
| --- | --- | --- | --- | --- |
| `x` | Tensor | [R, G*D], BF16 | required | 连续 NPU 输入；宽度需被 `group_size` 整除。 |
| `weight` | Tensor | [G*D], BF16 | required | `x` 同设备连续权重；在 FP32 中加 1。 |
| `group_size` | int | — | required | 整除 `x.shape[1]` 的正整数 `D`。 |
| `eps` | float | — | required | 有限正数。 |
| `impl` | str | — | "auto" | 仅关键字参数：`auto`、`tilelang`、`triton`、`torch_native`。 |

| 返回值 | 类型 | 形状 | 类型 | 设备 / 布局 |
| --- | --- | --- | --- | --- |
| `output` | Tensor | `x.shape` | BF16 | 输入设备；新分配的连续张量。 |

## tilelang

在 `arch35` 且安装 TileLang-Ascend（CANN 9.2+）时可用，要求 `x`/`weight` 连续 BF16 且 `group_size` 为 `[64, 16384]` 内的 64 倍数，走单遍 AIV SimdVF 核。显式指定 `impl="tilelang"` 时对不支持的形状抛出 `ValueError`。

## triton

启动前检查输入元数据，支持任意正整数 `(G, D)`、graph capture 以及原地更新输入后的 replay。

## torch_native

独立 CPU FP64 参考实现，结果返回输入设备。仅在图外使用，通过 `impl="torch_native"` 显式选择。

## 示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.norm import grouped_gemma_rmsnorm

x = torch.randn(1, 8192, device="npu", dtype=torch.bfloat16)
weight = torch.zeros(8192, device="npu", dtype=x.dtype)
y = grouped_gemma_rmsnorm(x, weight, 2048, 1e-6, impl="auto")
```
