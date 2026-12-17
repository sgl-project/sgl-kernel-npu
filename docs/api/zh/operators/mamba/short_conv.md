# short_conv

## 硬件支持

| impl | arch22 | arch35 |
| --- | --- | --- |
| `triton` / `auto` | 支持 | 支持 |
| `torch_native` | 支持 | 支持 |

使用 `triton` 或 `auto` 时，CANN 9.1 支持 `W=1..4`。`W=5..8` 请使用 CANN 9.2 或更高版本。
例如，在 arch35 上，CANN 9.1.0 编译 `B=1, W=6` 的 BF16 用例时会超出向量栈上限。

## 签名

`auto` → `triton`。

```python
from sgl_kernel_npu.operators.mamba import short_conv

def short_conv(conv_input, weight, dilation, *, single_token=False, impl="auto"):
    ...
```

## 说明

通用膨胀深度一维短卷积：输入为 `[B, C, (K-1)*dilation + W]`（`C >= 1`、`W >= 1`），权重为 `[C, 1, K]`（`K >= 1`），两者使用相同 BF16/FP16 类型；`dilation` 为正整数。输出连续 `[B, W, C]`；`single_token=True` 要求 `W == 1`，输出 `[B, C]`。状态更新和 SiLU 由框架负责。

所有张量位于同一 NPU，输入不修改；零 batch 返回空输出。

`out[b, t, c] = sum_j conv_input[b, c, t + dilation * j] * weight[c, 0, j]`，`j = 0..K-1`。乘积在 FP32 中累加，最后转换为输入类型。

## 参数与返回值

| 参数 | 类型 | 形状 / 类型 | 默认值 | 约束 |
| --- | --- | --- | --- | --- |
| `conv_input` | Tensor | [B, C, (K-1)*dilation + W], BF16/FP16 | required | 连续 NPU 张量；`C >= 1`、`W >= 1`。 |
| `weight` | Tensor | [C, 1, K], `conv_input.dtype` | required | 同设备连续张量；`K >= 1`。 |
| `dilation` | int | — | required | 正整数（`>= 1`）。 |
| `single_token` | bool | — | False | 仅 `W == 1`；去掉 token 维。 |
| `impl` | str | — | "auto" | 仅关键字参数：`auto`、`triton`、`torch_native`。 |

| 返回值 | 类型 | 形状 | 类型 | 设备 / 布局 |
| --- | --- | --- | --- | --- |
| `output` | Tensor | `[B, W, C]` 或 `[B, C]` | `conv_input.dtype` | 输入设备；新分配的连续张量。 |

## triton

默认实现。启动前检查输入元数据，支持 graph capture，以及原地更新输入后的 replay。

## torch_native

使用原生 NPU 卷积的独立参考实现。仅在图外使用，通过 `impl="torch_native"` 显式选择。

## 示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.mamba import short_conv

x = torch.randn(1, 8192, 13, device="npu", dtype=torch.bfloat16)
w = torch.randn(8192, 1, 4, device="npu", dtype=x.dtype)
y = short_conv(x, w, 3, impl="auto")
```
