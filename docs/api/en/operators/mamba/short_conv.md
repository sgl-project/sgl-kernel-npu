# short_conv

## Hardware support

| impl | arch22 | arch35 |
| --- | --- | --- |
| `triton` / `auto` | Supported | Supported |
| `torch_native` | Supported | Supported |

For `triton` and `auto`, CANN 9.1 supports `W=1..4`. Use CANN 9.2 or later for `W=5..8`.
For example, on arch35 the CANN 9.1.0 compiler exceeds the vector stack limit for BF16 inputs with `B=1, W=6`.

## Signature

`auto` → `triton`.

```python
from sgl_kernel_npu.operators.mamba import short_conv

def short_conv(conv_input, weight, dilation, *, single_token=False, impl="auto"):
    ...
```

## Description

General dilated depthwise 1D short convolution. Input `[B, C, (K-1)*dilation + W]` (`C >= 1`, `W >= 1`); matching BF16/FP16 weight `[C, 1, K]` (`K >= 1`); positive integer `dilation >= 1`. Returns contiguous `[B, W, C]`, or `[B, C]` for `single_token=True` (`W=1`). `auto` selects `triton`.

All tensors are on the same NPU. Inputs are not modified; zero batches return empty output.

`out[b, t, c] = sum_j conv_input[b, c, t + dilation * j] * weight[c, 0, j]`, `j = 0..K-1`. Products accumulate in FP32 and round once to the input dtype.

## Parameters and return value

| Parameter | Type | Shape / dtype | Default | Constraints |
| --- | --- | --- | --- | --- |
| `conv_input` | Tensor | [B, C, (K-1)*dilation + W], BF16/FP16 | required | Contiguous NPU tensor; `C >= 1`, `W >= 1`. |
| `weight` | Tensor | [C, 1, K], `conv_input.dtype` | required | Contiguous on the same NPU; `K >= 1`. |
| `dilation` | int | — | required | Positive integer (`>= 1`). |
| `single_token` | bool | — | False | Requires `W == 1`; removes the token dimension. |
| `impl` | str | — | "auto" | Keyword-only: `auto`, `triton`, `torch_native`. |

| Return | Type | Shape | Dtype | Device / layout |
| --- | --- | --- | --- | --- |
| `output` | Tensor | `[B, W, C]` or `[B, C]` | `conv_input.dtype` | Input device; contiguous, newly allocated. |

## triton

Default implementation. Checks input metadata before launch. Supports graph capture and replay after in-place input updates.

## torch_native

Independent reference using native NPU convolution. Use outside graph capture. Select explicitly with `impl="torch_native"`.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.mamba import short_conv

x = torch.randn(1, 8192, 13, device="npu", dtype=torch.bfloat16)
w = torch.randn(8192, 1, 4, device="npu", dtype=x.dtype)
y = short_conv(x, w, 3, impl="auto")
```
