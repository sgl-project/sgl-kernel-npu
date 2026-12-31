# resample_rows_u8

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Supported | Supported |
| `torch_native` | Supported | Supported |

## Signature

```python
from sgl_kernel_npu.operators.multimodal import resample_rows_u8

def resample_rows_u8(x, indices, weights, *, precision_bits, impl="auto"):
    ...
```

`auto` selects `triton`.

## Description

Filter a byte matrix along its row axis using signed fixed-point coefficients. Each output row shares source indices and weights across all columns. Clamp indices to the nearest valid row. Add half a unit, shift right arithmetically and saturate the result to [0, 255].

## Parameters

Use contiguous inputs on the same NPU. All dimensions must be positive and each input and output must contain fewer than `2**31` elements. The caller must keep products and partial sums including the rounding bias within int32 range.

| Parameter | Type | Description |
| --- | --- | --- |
| `x` | uint8 Tensor `[H,W]` | Byte rows. Contiguous pixel channels can be flattened into the column dimension. |
| `indices` | int32 Tensor `[K,R]` | K source row indices per output row. |
| `weights` | int32 Tensor `[K,R]` | Signed coefficients scaled by `2**precision_bits`. |
| `precision_bits` | int | Number of fractional bits, from 1 to 31. |
| `impl` | str | Defaults to `auto`. Also accepts `triton` and `torch_native`. |

## Return value

| Value | Type | Description |
| --- | --- | --- |
| Output | uint8 Tensor `[R,W]` | Contiguous filtered rows on the input device. |

## triton

Each program filters a contiguous segment of an output row, sharing each index and weight across columns. It accumulates locally and writes bytes once. Image dimensions and tap count remain dynamic.

## torch_native

Gather rows in tap order, accumulate in int32, then round and saturate once.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.multimodal import resample_rows_u8

x = torch.tensor([[0, 17], [255, 21]], device="npu", dtype=torch.uint8)
indices = torch.tensor([[0], [1]], device="npu", dtype=torch.int32)
weights = torch.ones_like(indices)
y = resample_rows_u8(x, indices, weights, precision_bits=1)
assert y.tolist() == [[128, 19]]
```
