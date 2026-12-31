# engram_gate

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 支持 | 未验证 |
| `torch_native` | 支持 | 未验证 |

## 函数签名

```python
from sgl_kernel_npu.operators.activation import engram_gate

engram_gate(residual, key_value, query_weight, key_weight, eps, clamp_value,
            *, query=None, input_ids=None, image_token_id=None, impl="auto")
```

## 功能说明

对每个 token 的每一路残差，计算查询和键的加权点积，除以二者各自的均方根及隐藏维度的平方根。对得分的绝对值应用下限、开平方、恢复符号，再用 sigmoid 得到门值。将门值乘共享值向量后加到原始残差上。各路独立归一化，图像 token 直接保留原始残差。

## 参数与返回值

所有张量必须连续且位于同一设备。`T` 为 token 数，`C` 为正数，表示残差路数。`D` 为 1024 至 8192 之间的 1024 的整数倍。

| 参数 | 类型与形状 | 说明 |
| --- | --- | --- |
| `residual` | BF16 `[T, C, D]` | 原始残差，默认也作为查询。 |
| `key_value` | BF16 `[T, (C+1)*D]` | 各路的键，后接共享值向量。 |
| `query_weight`、`key_weight` | BF16 或 FP32 `[C, D]` | 各路权重，以 FP32 相乘。 |
| `eps` | float | 加到均方值上的正数。 |
| `clamp_value` | float | 得分绝对值的非负下限。 |
| `query` | FP32 `[T, C, D]` 或 None | 可传投影后的查询，如 `residual.float() @ basis.T`，不改变残差的基。 |
| `input_ids`、`image_token_id` | int32 或 int64 `[T]` 和非负 int32 标量 | 同时传入或同时省略。匹配的行跳过门控。 |
| `impl` | str | `auto` 使用 `triton`，`torch_native` 为参考实现。 |

返回新的 BF16 `[T, C, D]` 张量。不修改输入。

## triton 实现

每个程序处理一个 token 的一路，按 1024 元素分块做 FP32 归约，与逐算子执行可能有舍入差异。对负零，arch22 读取 FP32 符号位，arch35 使用与零的数值比较。

## torch_native 实现

使用 FP32 张量归约和相同的符号判断，仅在输出时转为 BF16。

## 示例

```python
import torch
from sgl_kernel_npu.operators.activation import engram_gate

residual = torch.randn(8, 4, 5120, device="npu", dtype=torch.bfloat16)
key_value = residual.new_ones((8, 5 * 5120))
gain = torch.ones(4, 5120, device=residual.device)
output = engram_gate(residual, key_value, gain, gain, 1e-6, 1e-6)
```
