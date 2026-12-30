# add_rmsnorm

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 支持 | 支持 |
| `torch_native` | 支持 | 支持 |

## 函数签名

```python
from sgl_kernel_npu.operators.multimodal import add_rmsnorm

def add_rmsnorm(x, branch, weight, eps, *, out, impl="auto"):
    ...
```

`auto` 选择 `triton`。

## 功能说明

将 `x` 与 `branch` 相加，先将残差舍入为 BF16，再用 FP32 计算每行的均方值、平方根倒数和缩放结果。最后将归一化结果舍入为 BF16。

残差与 BF16 加法结果保持一致。FP32 归约顺序不同，归一化结果可能舍入到相邻的 BF16 值。每行独立计算，整图、多图打包和局部分片均使用同一接口。

## 参数

所有张量须连续且位于同一张 NPU 上。T、D 须为正，T × D 小于 `2**31`。除明确允许外，输出不得与其他张量重叠。

| 参数 | 类型 | 说明与约束 |
| --- | --- | --- |
| `x, branch` | BF16 Tensor `[T,D]` | 形状相同，D 为不超过 1024 的 2 的幂。 |
| `weight` | FP32 Tensor `[D]` | 逐通道缩放权重。 |
| `eps` | float | 加到均方值上的 FP32 正规正数。 |
| `out` | 两个 BF16 Tensor `[T,D]` | 依次写入残差和归一化结果。首个缓冲区可与 x 使用完全相同的字节范围，允许独立的连续视图。 |
| `impl` | str | 默认 `auto`，也可选择 `triton` 或 `torch_native`。 |

## 返回值

| 返回值 | 类型 | 说明 |
| --- | --- | --- |
| `out` | tuple | 返回传入的两个缓冲区。 |

## triton

一次启动完成残差相加、FP32 均方值计算和两个 BF16 输出的写回，无需按原图分配临时缓冲区。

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
