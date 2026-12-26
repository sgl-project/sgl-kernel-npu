# add_residual_square

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 已验证 | 已验证 |
| `torch_native` | 已验证 | 已验证 |

## 函数签名

```python
from sgl_kernel_npu.operators.multimodal import add_residual_square

def add_residual_square(x, branch, *, out, impl="auto"):
    ...
```

`auto` 选择 `triton`。

## 功能说明

将分支输出加到残差上。和先舍入为 BF16，再转为 FP32 逐元素平方。调用方可按每张图的原始形状分别求均值。

## 参数

所有张量须连续且位于同一张 NPU 上。各维须为正，输入矩阵元素数须小于 `2**31`。除明确允许外，输出不得与其他张量重叠。

| 参数 | 类型 | 说明与约束 |
| --- | --- | --- |
| `x, branch` | BF16 Tensor `[T,D]` | 形状相同，D 必须是 2 的幂且不超过 1024。 |
| `out` | tuple (BF16, FP32) of Tensors `[T,D]` | 预分配残差与平方值，首个缓冲区可直接使用 x。 |
| `impl` | str | 默认 `auto`，也可选择 `triton` 或 `torch_native`。 |

## 返回值

| 返回值 | 类型 | 说明 |
| --- | --- | --- |
| `out` | tuple | 返回写入 BF16 残差和 FP32 平方值的原缓冲区。 |

## triton

同一分块写回两路结果，省去重新读取残差。

## torch_native

调用 `torch.add`，转为 FP32 后调用 `torch.square`。

## 示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.multimodal import add_residual_square

x = torch.randn(32, 1024, device="npu", dtype=torch.bfloat16)
branch = torch.randn_like(x)
squares = torch.empty_like(x, dtype=torch.float32)
residual, squares = add_residual_square(x, branch, out=(x, squares), impl="triton")
assert squares.shape == residual.shape
```
