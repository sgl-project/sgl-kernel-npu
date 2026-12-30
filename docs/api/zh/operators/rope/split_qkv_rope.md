# split_qkv_rope

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 支持 | 支持 |
| `torch_native` | 支持 | 支持 |

## 函数签名

```python
from sgl_kernel_npu.operators.rope import split_qkv_rope

def split_qkv_rope(projection, cos, sin, *, out, impl="auto"):
    ...
```

`auto` 选择 `triton`。

## 功能说明

按行拆分 Q、K、V 或 K、V。将 Q 和 K 的每个头分成前半部 a 和后半部 b，按 `(a*c - b*s, b*c + a*s)` 在 FP32 下旋转。V 原样复制。

## 参数

所有张量须连续且位于同一张 NPU 上。各维须为正，输入矩阵元素数须小于 `2**31`。各输出缓冲区之间、输出与任一输入之间均不得重叠。直接将投影张量切片用作输出，可能覆盖尚未读取的 K 或 V。

| 参数 | 类型 | 说明与约束 |
| --- | --- | --- |
| `projection` | BF16 Tensor `[T,P*H*D]` | P 为 2（KV）或 3（QKV），H 为头数，头维度 D ≥ 4。H*D 必须是 2 的幂且不超过 1024。 |
| `cos, sin` | FP32 Tensor `[T,D/2]` or `[T,D]` | 两张表形状相同，仅读取各自的前 D/2 列。 |
| `out` | tuple of P BF16 Tensors `[T,H,D]` | 按投影顺序预分配各输出张量。 |
| `impl` | str | 默认 `auto`，也可选择 `triton` 或 `torch_native`。 |

## 返回值

| 返回值 | 类型 | 说明 |
| --- | --- | --- |
| `out` | tuple | 返回原缓冲区，包含旋转后的 Q/K 和原始 V。 |

## triton

一次启动完成投影拆分、半维旋转和分路写回。

## torch_native

拆分投影并拼接旋转后的两个半头。

## 示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.rope import split_qkv_rope

projection = torch.randn(32, 3072, device="npu", dtype=torch.bfloat16)
angle = torch.randn(32, 32, device="npu", dtype=torch.float32)
out = tuple(projection.new_empty(32, 16, 64) for _ in range(3))
q, k, v = split_qkv_rope(projection, angle.cos(), angle.sin(), out=out, impl="triton")
assert v.shape == (32, 16, 64)
```
