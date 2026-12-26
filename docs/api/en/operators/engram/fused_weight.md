# fused_weight

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `tilelang` | Unsupported | Supported |
| `auto` | Supported (uses `torch_native`) | Supported (uses `tilelang` for BF16 when available, `torch_native` for FP32) |
| `torch_native` | Supported | Supported |

`auto` selects TileLang-Ascend on arch35 (Ascend 950) for BF16 inputs when the
installed TileLang build exposes the arch35 SimdVF API and the inputs satisfy
the kernel layout constraints; FP32 inputs select `torch_native` under `auto`
because PyTorch is faster in FP32. Set `SGL_NPU_DISABLE_TILELANG=1` to make
`auto` skip TileLang and use `torch_native` (an explicit `impl="tilelang"` is
not affected). Explicit `impl="tilelang"` supports both BF16 and FP32 on arch35
with the TileLang-Ascend toolchain.

## Signature

```python
from sgl_kernel_npu.operators.engram import fused_weight

def fused_weight(weight_hidden, weight_embed, *, impl="auto"):
    ...
```

## Description

Computes the elementwise FP32 product of the two Engram gate gains:

```text
weight_fused = weight_hidden.float() * weight_embed.float()
```

The result is FP32 with the same `[hc_mult, hidden_size]` shape as the inputs.
The operator is inference-only and validates all tensor metadata before dispatch.
For `hidden_size` divisible by 256, TileLang uses 256-element tiles; for other
multiples of 128 it uses 128-element tiles.

## Parameters

| Name | Type | Default | Contract |
| --- | --- | --- | --- |
| `weight_hidden` | Tensor | required | Contiguous NPU `[hc_mult, hidden_size]`, BF16 or FP32; `hidden_size % 128 == 0` for TileLang |
| `weight_embed` | Tensor | required | Same shape, dtype, and device as `weight_hidden`, contiguous |
| `impl` | str | `"auto"` | Keyword-only: `"auto"`, `"tilelang"`, or `"torch_native"` |

## Return value

| Name | Type | Contract |
| --- | --- | --- |
| `weight_fused` | Tensor | FP32 `[hc_mult, hidden_size]` on the input device |

## tilelang backend

Uses an Ascend 950 AIV SimdVF kernel with `T.Persistent` tiling and a three-stage
UB pipeline. BF16 inputs are widened to FP32 before multiplication; FP32 inputs
are multiplied directly. Explicit `impl="tilelang"` raises `ValueError` for
shapes outside the contract instead of falling back.

## torch_native backend

Independent PyTorch implementation: `weight_hidden.float() * weight_embed.float()`.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.engram import fused_weight

hidden = torch.randn(4, 5120, device="npu", dtype=torch.bfloat16)
embed = torch.randn(4, 5120, device="npu", dtype=torch.bfloat16)
weight = fused_weight(hidden, embed)
```
