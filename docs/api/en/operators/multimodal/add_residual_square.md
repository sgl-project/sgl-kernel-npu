# add_residual_square

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Verified | Verified |
| `torch_native` | Verified | Verified |

## Signature

```python
from sgl_kernel_npu.operators.multimodal import add_residual_square

def add_residual_square(x, branch, *, out, impl="auto"):
    ...
```

`auto` selects `triton`.

## Description

Add a branch to the residual. Convert the rounded BF16 sum to FP32 and square it elementwise. The caller can reduce the squares separately for each image.

## Parameters

Use contiguous tensors on the same NPU. Dimensions must be positive and the input matrix must contain fewer than `2**31` elements. Avoid overlapping outputs unless explicitly allowed.

| Parameter | Type | Description and constraints |
| --- | --- | --- |
| `x, branch` | BF16 Tensor `[T,D]` | Same shape. D must be a power of two ≤ 1024. |
| `out` | tuple (BF16, FP32) of Tensors `[T,D]` | Preallocate the residual and squares. The first buffer may be x itself. |
| `impl` | str | Default `auto`. Also accepts `triton` and `torch_native`. |

## Return value

| Value | Type | Description |
| --- | --- | --- |
| `out` | tuple | The BF16 residual and its FP32 squares in the supplied buffers. |

## triton

Write both results from one tile without rereading the residual.

## torch_native

Use `torch.add` followed by FP32 conversion and `torch.square`.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.multimodal import add_residual_square

x = torch.randn(32, 1024, device="npu", dtype=torch.bfloat16)
branch = torch.randn_like(x)
squares = torch.empty_like(x, dtype=torch.float32)
residual, squares = add_residual_square(x, branch, out=(x, squares), impl="triton")
assert squares.shape == residual.shape
```
