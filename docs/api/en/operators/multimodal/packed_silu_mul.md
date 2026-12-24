# packed_silu_mul

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Verified | Verified |
| `torch_native` | Verified | Verified |

## Signature

```python
from sgl_kernel_npu.operators.multimodal import packed_silu_mul

def packed_silu_mul(x, *, out=None, impl="auto"):
    ...
```

`auto` selects `triton`.

## Description

Compute `BF16(BF16(silu(gate)) * up)`. Rounding the activation before multiplication preserves the eager BF16 intermediate.

## Parameters

Use contiguous tensors on the same NPU. Dimensions must be positive and the input matrix must contain fewer than `2**31` elements. Avoid overlapping outputs unless explicitly allowed.

| Parameter | Type | Description and constraints |
| --- | --- | --- |
| `x` | BF16 Tensor `[T,2*D]` | Each row contains D gate values followed by D up values. |
| `out` | BF16 Tensor `[T,D]` | Optional contiguous destination. Must not overlap the input. |
| `impl` | str | Default `auto`. Also accepts `triton` and `torch_native`. |

## Return value

| Value | Type | Description |
| --- | --- | --- |
| `output` | BF16 Tensor `[T,D]` | The supplied buffer, or a new contiguous tensor if omitted. |

## triton

Tile both axes and read both halves directly from the packed input.

## torch_native

Split with `chunk`, then apply `F.silu` and multiply.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.multimodal import packed_silu_mul

x = torch.randn(32, 5632, device="npu", dtype=torch.bfloat16)
y = packed_silu_mul(x, impl="triton")
assert y.shape == (32, 2816)
```
