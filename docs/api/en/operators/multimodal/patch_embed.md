# patch_embed

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `torch_native` | Supported | Supported |

## Signature

```python
from sgl_kernel_npu.operators.multimodal import patch_embed

def patch_embed(x, weight, bias=None, *, impl="auto"):
    ...
```

`auto` selects `torch_native`.

## Description

Embed non-overlapping image patches with a convolution stem whose kernel equals its stride and has no padding. The patch matrix is produced by one layout copy and projected with a single matmul; the result is returned in channel-last order, so no separate transpose is needed. Use it for vision-tower stems where the framework convolution would pick a slow path on this device.

## Parameters

| Parameter | Type | Description and constraints |
| --- | --- | --- |
| `x` | Tensor `[N,C,H,W]` | NPU image tensor; FP32, FP16 or BF16. `H` and `W` must be divisible by `K`. Noncontiguous inputs are copied. |
| `weight` | Tensor `[O,C,K,K]` | Stem weight with square kernel `K`; `C` must match `x`. |
| `bias` | Tensor `[O]` or None | Optional per-channel bias, cast to the input dtype. |
| `impl` | str | `auto` (default) or `torch_native`. |

## Return value

| Value | Type | Description |
| --- | --- | --- |
| `patch_embed` | Tensor `[N,H//K,W//K,O]` | Same dtype and device as `x`, contiguous, patch rows ordered by (channel, kernel row, kernel col). |

## torch_native

Views the image as `[N, C, H//K, K, W//K, K]`, permutes to `[N, H//K, W//K, C, K, K]`, flattens to the patch matrix, and multiplies by the flattened weight with the bias fused via `addmm`.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.multimodal import patch_embed

x = torch.randn((1, 3, 64, 64), device="npu", dtype=torch.bfloat16)
weight = torch.randn((768, 3, 16, 16), device="npu", dtype=torch.bfloat16)
out = patch_embed(x, weight, impl="torch_native")
assert out.shape == (1, 4, 4, 768)
```
