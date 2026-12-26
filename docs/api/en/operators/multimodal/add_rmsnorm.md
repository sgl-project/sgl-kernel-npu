# add_rmsnorm

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Verified | Unsupported |
| `torch_native` | Verified | Unsupported |

## Signature

```python
from sgl_kernel_npu.operators.multimodal import add_rmsnorm

def add_rmsnorm(x, branch, weight, eps, *, out, impl="auto"):
    ...
```

`auto` selects `triton`.

## Description

Add the branch to the residual and round to BF16 before computing each row's FP32 mean square. Return both the residual and its RMS-normalized value.

On arch35 the original grid shape affects the reduction order. Use [add_residual_square](add_residual_square.md), compute the mean at the original image shape, then call [rmsnorm_from_mean_square](rmsnorm_from_mean_square.md).

## Parameters

Use contiguous tensors on one NPU with positive T and D and fewer than `2**31` elements per matrix. Outputs must be disjoint from other tensors except as noted.

| Parameter | Type | Description and constraints |
| --- | --- | --- |
| `x, branch` | BF16 Tensor `[T,D]` | Same shape. D is a power of two up to 1024. |
| `weight` | FP32 Tensor `[D]` | Per-channel scale. |
| `eps` | float | Positive normal FP32 value added to the mean square. |
| `out` | Pair of BF16 Tensors `[T,D]` | Residual and normalized output. The first buffer may be x itself. |
| `impl` | str | Default `auto`. Also accepts `triton` and `torch_native`. |

## Return value

| Value | Type | Description |
| --- | --- | --- |
| `out` | tuple | The two supplied buffers in the same order. |

## triton

Each tile adds, squares, reduces and scales its rows without writing the FP32 square matrix to device memory.

## torch_native

Write the BF16 residual with `torch.add`, then compute the mean square, `torch.rsqrt` and scaling in FP32.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.multimodal import add_rmsnorm

x = torch.randn(32, 1024, device="npu", dtype=torch.bfloat16)
branch = torch.randn_like(x)
weight = torch.ones(1024, device="npu", dtype=torch.float32)
residual, normalized = add_rmsnorm(x, branch, weight, 1e-6, out=(x, torch.empty_like(x)))
assert residual is x and normalized.shape == x.shape
```
