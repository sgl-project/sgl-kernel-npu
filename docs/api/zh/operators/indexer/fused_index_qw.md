# fused_index_qw

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `tilelang` | 不支持 | 支持 |
| `torch_native` | 不支持 | 支持 |

## 函数原型

```python
from sgl_kernel_npu.operators.indexer import fused_index_qw

def fused_index_qw(q, cos, sin, w, weight_scale, *, native_weights=False, impl="auto"):
    ...
```

## 功能说明

对 Index-Q 的最后 64 个通道做交错 RoPE，舍入为 BF16 后将全部 128 个通道按 32 个一组量化。各头权重乘以缩放系数，先舍入为 BF16，再按需转换为 FP32。输入保持不变，T 可以为零。

## 参数与返回值

所有张量均位于同一张 Ascend 950 NPU 上。除非另有说明，输入张量应连续。

| 参数 | 类型 | 形状 | 数据类型 | 默认值 | 说明与约束 |
| --- | --- | --- | --- | --- | --- |
| `q` | `torch.Tensor` | `[T, 32, 128]` | `bfloat16` | 必填 | MXFP4 正常量化范围内的有限值。最后两维步长为 128 和 1，行步长至少为 4096。 |
| `cos` | `torch.Tensor` | `[T, 64]` | `bfloat16` | 必填 | 每个余弦系数连续重复两次。 |
| `sin` | `torch.Tensor` | `[T, 64]` | `bfloat16` | 必填 | 按相同方式配对的正弦行。 |
| `w` | `torch.Tensor` | `[T, 32]` | `bfloat16` | 必填 | 缩放前的各头权重。 |
| `weight_scale` | `float, int` | — | — | 必填 | 有限的权重乘数。 |
| `native_weights` | `bool` | — | — | `False` | 仅限关键字参数。设为 `True` 可输出 DeepGEMM 所需的 BF16 权重。 |
| `impl` | `str` | — | — | `"auto"` | 仅限关键字参数。`"auto"` 选择 `"tilelang"`。 |

| 返回值 | 类型 | 形状 | 数据类型 | 说明与约束 |
| --- | --- | --- | --- | --- |
| `packed` | `torch.Tensor` | `[T, 32, 64]` | `uint8` | 每字节打包两个 E2M1 值，第一个值占低 4 位。 |
| `scales` | `torch.Tensor` | `[T, 32, 2, 2]` | `uint8` | 每个头有四个 E8M0 指数。 |
| `weights` | `torch.Tensor` | `[T, 32]` | `float32, bfloat16` | 缩放后的权重，默认为 FP32。 |

## tilelang 后端

依赖支持 SimdVF 的 TileLang-Ascend。旋转使用 FP32 运算。量化采用 2 的幂次缩放、E2M1 最近偶数舍入及 ±6 饱和截断，无零点偏移。

## torch_native 后端

在 CPU 上计算旋转和量化，结果返回输入所在的 NPU。仅用于图捕获之外的精度对比。

## 调用示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.indexer import fused_index_qw

q = torch.randn(8, 32, 128, dtype=torch.bfloat16, device="npu")
w = torch.randn(8, 32, dtype=torch.bfloat16, device="npu")
angles = torch.randn(8, 32).repeat_interleave(2, -1)
cos, sin = angles.cos().bfloat16().npu(), angles.sin().bfloat16().npu()
packed, scales, weights = fused_index_qw(
    q, cos, sin, w, (128 * 32) ** -0.5, native_weights=True, impl="auto"
)
assert packed.shape == (8, 32, 64) and scales.shape == (8, 32, 2, 2)
assert weights.dtype == torch.bfloat16
```
