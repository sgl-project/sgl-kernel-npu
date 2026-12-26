# add_rmsnorm

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 已验证 | 不支持 |
| `torch_native` | 已验证 | 不支持 |

## 函数签名

```python
from sgl_kernel_npu.operators.multimodal import add_rmsnorm

def add_rmsnorm(x, branch, weight, eps, *, out, impl="auto"):
    ...
```

`auto` 选择 `triton`。

## 功能说明

将分支输出加到残差上，先将和舍入为 BF16，再对每一行求 FP32 均方值并做 RMSNorm。一次调用返回残差和归一化结果。

在 arch35 上，原图形状会影响均值归约顺序。请用 [add_residual_square](add_residual_square.md) 计算平方值，按照原图形状求均值，再调用 [rmsnorm_from_mean_square](rmsnorm_from_mean_square.md)。

## 参数

所有张量须连续且位于同一张 NPU 上。T、D 须为正，T × D 小于 `2**31`。除明确允许外，输出不得与其他张量重叠。

| 参数 | 类型 | 说明与约束 |
| --- | --- | --- |
| `x, branch` | BF16 Tensor `[T,D]` | 形状相同，D 为不超过 1024 的 2 的幂。 |
| `weight` | FP32 Tensor `[D]` | 逐通道缩放权重。 |
| `eps` | float | 加到均方值上的 FP32 正规正数。 |
| `out` | 两个 BF16 Tensor `[T,D]` | 依次写入残差和归一化结果。首个缓冲区可直接复用 x。 |
| `impl` | str | 默认 `auto`，也可选择 `triton` 或 `torch_native`。 |

## 返回值

| 返回值 | 类型 | 说明 |
| --- | --- | --- |
| `out` | tuple | 返回传入的两个缓冲区。 |

## triton

在同一个分块内完成加法、平方、行归约和缩放，省去中间 FP32 平方矩阵的读写。

## torch_native

用 `torch.add` 写入 BF16 残差，再用 FP32 求均方值、计算 `torch.rsqrt` 并缩放。

## 示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.multimodal import add_rmsnorm

x = torch.randn(32, 1024, device="npu", dtype=torch.bfloat16)
branch = torch.randn_like(x)
weight = torch.ones(1024, device="npu", dtype=torch.float32)
residual, normalized = add_rmsnorm(x, branch, weight, 1e-6, out=(x, torch.empty_like(x)))
assert residual is x and normalized.shape == x.shape
```
