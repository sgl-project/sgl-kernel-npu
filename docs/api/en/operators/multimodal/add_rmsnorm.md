# add_rmsnorm

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Supported | Supported |
| `torch_native` | Supported | Supported |

## Signature

```python
from sgl_kernel_npu.operators.multimodal import add_rmsnorm

def add_rmsnorm(x, branch, weight, eps, *, out, impl="auto"):
    ...
```

`auto` selects `triton`.

## Description

Add `x` and `branch`, round the residual to BF16, then compute the row mean square, reciprocal square root and scaling in FP32. Round the normalized output to BF16.

The residual must match the BF16 sum exactly. Different FP32 reduction orders can round the normalized output to adjacent BF16 values. Each row is independent, so the same operator handles complete images, packed images and local shards.

## Parameters

Use contiguous tensors on one NPU with positive T and D and fewer than `2**31` elements per matrix. Outputs must be disjoint from other tensors except as noted.

| Parameter | Type | Description and constraints |
| --- | --- | --- |
| `x, branch` | BF16 Tensor `[T,D]` | Same shape. D is a power of two up to 1024. |
| `weight` | FP32 Tensor `[D]` | Per-channel scale. |
| `eps` | float | Positive normal FP32 value added to the mean square. |
| `out` | Pair of BF16 Tensors `[T,D]` | Residual and normalized output. The first buffer may cover exactly the same bytes as x, including an equivalent contiguous view. |
| `impl` | str | Default `auto`. Also accepts `triton` and `torch_native`. |

## Return value

| Value | Type | Description |
| --- | --- | --- |
| `out` | tuple | The two supplied buffers in the same order. |

## triton

One kernel adds the residual, computes the FP32 mean square and writes both BF16 outputs. It needs no full-image scratch buffer.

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
