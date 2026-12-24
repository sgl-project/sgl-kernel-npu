# packed_silu_mul

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 已验证 | 已验证 |
| `torch_native` | 已验证 | 已验证 |

## 函数签名

```python
from sgl_kernel_npu.operators.multimodal import packed_silu_mul

def packed_silu_mul(x, *, out=None, impl="auto"):
    ...
```

`auto` 选择 `triton`。

## 功能说明

计算 `BF16(BF16(silu(gate)) * up)`。先将激活值舍入到 BF16 再相乘，保留原生实现的中间精度。

## 参数

所有张量须连续且位于同一张 NPU 上。各维须为正，输入矩阵元素数须小于 `2**31`。除明确允许外，输出不得与其他张量重叠。

| 参数 | 类型 | 说明与约束 |
| --- | --- | --- |
| `x` | BF16 Tensor `[T,2*D]` | 每行前 D 列为 gate，后 D 列为 up。 |
| `out` | BF16 Tensor `[T,D]` | 可选的连续输出缓冲区，不能与输入重叠。 |
| `impl` | str | 默认 `auto`，也可选择 `triton` 或 `torch_native`。 |

## 返回值

| 返回值 | 类型 | 说明 |
| --- | --- | --- |
| `output` | BF16 Tensor `[T,D]` | 返回传入的缓冲区，未传入时分配新的连续张量。 |

## triton

沿行列分块，直接读取打包输入的两个半区。

## torch_native

用 `chunk` 拆分，调用 `F.silu` 后相乘。

## 示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.multimodal import packed_silu_mul

x = torch.randn(32, 5632, device="npu", dtype=torch.bfloat16)
y = packed_silu_mul(x, impl="triton")
assert y.shape == (32, 2816)
```
