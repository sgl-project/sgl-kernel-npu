# qsa_rmsnorm_mrope

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | BF16 | BF16、FP8 E4M3 |
| `torch_native` | BF16 | BF16、FP8 E4M3 |

## 函数原型

```python
from sgl_kernel_npu.operators.norm import qsa_rmsnorm_mrope

qsa_rmsnorm_mrope(
    tensor, weight, cos_sin, eps, mrope_section, rope_dim, positions=None,
    *, output_dtype=None, cache=None, cache_slots=None, impl="auto",
)
```

`auto` 默认选择 `triton`。表中列出的是输出类型，输入特征和权重仍使用 BF16。

收集 RoPE 行之前，可调用 `can_use_qsa_rmsnorm_mrope(input_dtype, weight_dtype, rope_dim, head_dim=tensor.shape[-1])` 检查 Triton 是否支持输入和权重类型、旋转宽度及头宽。省略 `head_dim` 时，按头宽 128 判断。

## 功能说明

逐 token、逐头沿 D 维用 FP32 计算 y = x * rsqrt(mean(x²) + eps) * (1 + weight)，再转为 BF16。将前 R 维对半配对，(a, b) 旋转为 (a cos − b sin, b cos + a sin)，每次乘积转为 BF16。其余维度保留归一化的值。

## 参数与返回值

所有张量位于同一 NPU。

| 参数 | 类型与形状 | 含义与约束 |
| --- | --- | --- |
| `tensor` | BF16 [T, H, D] | 输入特征，末维步长为 1。 Triton 支持的头宽 D 最大为 128。 |
| `weight` | BF16 [D] | 连续的 Gemma 缩放偏移量。 |
| `cos_sin` | BF16/FP32 tensor | 先余弦后正弦，末维步长为 1。可传文本行 [T, R]、三轴已选行 [3, T, R]，或搭配 positions 的查找表 [P, R]。 |
| `eps` | float | 求平方根倒数前加到均方上。 |
| `mrope_section` | list[int] | 三轴交错位置的三个分段宽度；文本行忽略此参数。 |
| `rope_dim` | int | 旋转宽度 R，在 [2, D] 内且为 2 的幂。 |
| `positions` | int32/int64 [3, T] 或 None | 默认 None 表示已选好旋转行。直接查表时传三轴坐标，索引范围 [-P, P)。 |
| `output_dtype` | `None` 或 `torch.float8_e4m3fn` | `None` 保留 BF16。仅 arch35 支持 E4M3 输出，缩放系数为 1，溢出的有限值饱和至 ±448。 |
| `cache` | E4M3 [S,1,D] | 连续且可写的压缩 K 缓存，S > 0，H = 1。与 cache_slots 同时传入。 |
| `cache_slots` | int32/int64 [T] | 连续向量。跳过 [0,S) 之外的槽，槽 0 可写。只有占位槽可以重复。 |
| `impl` | str | 仅限关键字，可选 `"auto"`、`"triton"`、`"torch_native"`。 |

| 返回值 | 含义 |
| --- | --- |
| BF16 / FP8 E4M3 [T, H, D] | 已归一化的特征，前 R 维已旋转。 |
| FP8 E4M3 [S, 1, D] | 传入 cache 时，就地写入并返回该缓存。 |

## triton 后端

融合归一化和旋转，直接查表时先将表项转为 BF16。输出 FP8 时，Triton 保留归一化和旋转结果的 BF16 舍入行为，在最终写回时转换为 E4M3。

## torch_native 后端

使用独立的 PyTorch 归一化和对半旋转计算。输出 FP8 时，先将 BF16 结果截断到 [-448, 448]，再转换为 E4M3。

## 调用示例

```python
import torch
from sgl_kernel_npu.operators.norm import qsa_rmsnorm_mrope

x = torch.randn(2, 4, 128, dtype=torch.bfloat16, device="npu")
w = x.new_zeros(128)
angles = torch.randn(8, 32, device=x.device)
cache = torch.cat((angles.cos(), angles.sin()), dim=1)
pos = torch.tensor([[0, 1], [2, 3], [4, 5]], device=x.device)
y = qsa_rmsnorm_mrope(x, w, cache, 1e-6, [11, 11, 10], 64, pos)
assert y.shape == x.shape

# 仅在 arch35 上可选
y_fp8 = qsa_rmsnorm_mrope(
    x, w, cache, 1e-6, [11, 11, 10], 64, pos, output_dtype=torch.float8_e4m3fn
)
```
