# rmsnorm_from_mean_square

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Verified | Verified |
| `torch_native` | Verified | Verified |

## Signature

```python
from sgl_kernel_npu.operators.multimodal import rmsnorm_from_mean_square

def rmsnorm_from_mean_square(x, mean_square, weight, eps, *, out, impl="auto"):
    ...
```

`auto` selects `triton`.

## Description

Compute `(x * rsqrt(mean_square + eps)) * weight` in FP32, then round to BF16. The caller supplies the row means so image grouping can preserve reduction order.

## Parameters

Use contiguous tensors on the same NPU. Dimensions must be positive and the input matrix must contain fewer than `2**31` elements. Avoid overlapping outputs unless explicitly allowed.

| Parameter | Type | Description and constraints |
| --- | --- | --- |
| `x` | BF16 Tensor `[T,D]` | D must be a power of two ≤ 1024. |
| `mean_square` | FP32 Tensor `[T,1]` | Mean of squared values for each row. |
| `weight` | FP32 Tensor `[D]` | Per-channel scale. |
| `eps` | float | Positive, normal FP32 value. |
| `out` | BF16 Tensor `[T,D]` | Preallocated output. |
| `impl` | str | Default `auto`. Also accepts `triton` and `torch_native`. |

## Return value

| Value | Type | Description |
| --- | --- | --- |
| `out` | BF16 Tensor `[T,D]` | The supplied buffer containing the normalized rows. |

## triton

Refine the reciprocal of the square root before applying the channel scale.

## torch_native

Use `torch.rsqrt` and two FP32 multiplications.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.multimodal import rmsnorm_from_mean_square

x = torch.randn(32, 1024, device="npu", dtype=torch.bfloat16)
means = x.float().square().mean(-1, keepdim=True)
weight = torch.ones(1024, device="npu", dtype=torch.float32)
y = rmsnorm_from_mean_square(x, means, weight, 1e-6, out=torch.empty_like(x), impl="triton")
assert y.shape == x.shape
```
