# rmsnorm_from_mean_square

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 已验证 | 已验证 |
| `torch_native` | 已验证 | 已验证 |

## 函数签名

```python
from sgl_kernel_npu.operators.multimodal import rmsnorm_from_mean_square

def rmsnorm_from_mean_square(x, mean_square, weight, eps, *, out, impl="auto"):
    ...
```

`auto` 选择 `triton`。

## 功能说明

以 FP32 计算 `(x * rsqrt(mean_square + eps)) * weight`，再舍入为 BF16。由调用方提供每行的平方均值，便于按图像保留原有归约顺序。

## 参数

所有张量须连续且位于同一张 NPU 上。各维须为正，输入矩阵元素数须小于 `2**31`。除明确允许外，输出不得与其他张量重叠。

| 参数 | 类型 | 说明与约束 |
| --- | --- | --- |
| `x` | BF16 Tensor `[T,D]` | D 必须是 2 的幂且不超过 1024。 |
| `mean_square` | FP32 Tensor `[T,1]` | 每行元素的平方均值。 |
| `weight` | FP32 Tensor `[D]` | 逐通道缩放系数。 |
| `eps` | float | 可表示为 FP32 正规数的正值。 |
| `out` | BF16 Tensor `[T,D]` | 预分配输出。 |
| `impl` | str | 默认 `auto`，也可选择 `triton` 或 `torch_native`。 |

## 返回值

| 返回值 | 类型 | 说明 |
| --- | --- | --- |
| `out` | BF16 Tensor `[T,D]` | 返回写入归一化结果的原缓冲区。 |

## triton

先修正平方根倒数的舍入误差，再乘逐通道权重。

## torch_native

使用 `torch.rsqrt` 和两次 FP32 乘法。

## 示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.multimodal import rmsnorm_from_mean_square

x = torch.randn(32, 1024, device="npu", dtype=torch.bfloat16)
means = x.float().square().mean(-1, keepdim=True)
weight = torch.ones(1024, device="npu", dtype=torch.float32)
y = rmsnorm_from_mean_square(x, means, weight, 1e-6, out=torch.empty_like(x), impl="triton")
assert y.shape == x.shape
```
