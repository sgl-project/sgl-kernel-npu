# short_conv

## 硬件支持

| impl | arch22 | arch35 |
| --- | --- | --- |
| `triton` / `auto` | 支持 | 支持 |
| `torch_native` | 支持 | 支持 |

使用 `triton` 或 `auto` 时，CANN 9.1 支持 `W=1..4`。`W=5..8` 请使用 CANN 9.2 或更高版本。
例如，在 arch35 上，CANN 9.1.0 编译 `B=1, W=6` 的 BF16 用例时会超出向量栈上限。

## 签名

`auto` → `triton`.

```python
from sgl_kernel_npu.operators.mamba import short_conv

def short_conv(conv_input, weight, dilation, *, single_token=False, impl="auto"):
    ...
```

## 说明

Qwen4 使用 `C=8192`，Qwen3.8 使用 `C=10240`。PLE 对每个通道独立做卷积，dilation 为 3。每个通道的输入包含 9 个历史位置和 W 个新 token（`1 <= W <= 8`）。例如，一次验证 6 个 token 时，输入为 `[B,10240,15]`，输出为 `[B,6,10240]`。状态更新和 SiLU 由调用方负责。

所有张量位于同一 NPU，输入不修改；零行返回空输出。

`out[b,t,c] = sum_j conv_input[b,c,t+3*j] * weight[c,0,j]`，j=0..3。乘积在 FP32 中累加，最后转换为输入类型。

## 参数与返回值

| 参数 | 类型 | 形状 / 类型 | 默认值 | 约束 |
| --- | --- | --- | --- | --- |
| `conv_input` | Tensor | [B,C,9+W], BF16/FP16 | required | 连续 NPU 张量；W=1..8。 |
| `weight` | Tensor | [C,1,4], conv_input.dtype | required | 同设备连续张量。 |
| `dilation` | int | — | required | 必须为 3。 |
| `single_token` | bool | — | False | 仅 W=1；去掉 token 维。 |
| `impl` | str | — | "auto" | 仅关键字参数：auto、triton、torch_native。 |

| 返回值 | 类型 | 形状 | 类型 | 设备 / 布局 |
| --- | --- | --- | --- | --- |
| `output` | Tensor | [B,W,C] or [B,C] | conv_input.dtype | 输入设备；新分配的连续张量。 |

## triton

默认实现。启动前检查输入元数据，支持 graph capture，以及原地更新输入后的 replay。

## torch_native

使用原生 NPU 卷积的独立参考实现。仅在图外使用，通过 `impl="torch_native"` 显式选择。

## 示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.mamba import short_conv

x = torch.randn(1, 10240, 13, device="npu", dtype=torch.bfloat16)
w = torch.randn(10240, 1, 4, device="npu", dtype=x.dtype)
y = short_conv(x, w, 3, impl="auto")
```
