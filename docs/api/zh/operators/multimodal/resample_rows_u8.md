# resample_rows_u8

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 支持 | 支持 |
| `torch_native` | 支持 | 支持 |

## 函数签名

```python
from sgl_kernel_npu.operators.multimodal import resample_rows_u8

def resample_rows_u8(x, indices, weights, *, precision_bits, impl="auto"):
    ...
```

`auto` 选择 `triton`。

## 功能说明

使用有符号定点系数对字节矩阵按行重采样。每个输出行使用一组源行索引和权重，所有列共享。越界索引取最近的有效行。累加后加半个单位，算术右移，再将结果限制在 0 到 255。

## 参数

所有输入须连续且位于同一张 NPU 上。各维度为正，输入及输出矩阵各自的元素数须小于 `2**31`。调用方应确保乘积和含舍入偏置的累加值都在 int32 范围内。

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `x` | uint8 Tensor `[H,W]` | 按行存放的字节，可将连续的像素通道合并到列维。 |
| `indices` | int32 Tensor `[K,R]` | 每个输出行的 K 个源行索引。 |
| `weights` | int32 Tensor `[K,R]` | 放大 `2**precision_bits` 倍的定点权重。 |
| `precision_bits` | int | 小数位数，范围为 1 到 31。 |
| `impl` | str | 默认 `auto`，也可选择 `triton` 或 `torch_native`。 |

## 返回值

| 返回值 | 类型 | 说明 |
| --- | --- | --- |
| 输出 | uint8 Tensor `[R,W]` | 与输入位于同一设备的连续张量，包含滤波后的各行。 |

## triton

每个程序处理一个输出行的连续列，分块复用索引和权重，累加后直接写回字节。滤波长度和图像尺寸均为运行时参数。

## torch_native

按权重顺序选择源行，用 int32 累加，最后一次性舍入并截断。

## 示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.multimodal import resample_rows_u8

x = torch.tensor([[0, 17], [255, 21]], device="npu", dtype=torch.uint8)
indices = torch.tensor([[0], [1]], device="npu", dtype=torch.int32)
weights = torch.ones_like(indices)
y = resample_rows_u8(x, indices, weights, precision_bits=1)
assert y.tolist() == [[128, 19]]
```
