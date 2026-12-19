# engram_gate

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Supported | Not verified |
| `torch_native` | Supported | Not verified |

## Signature

```python
from sgl_kernel_npu.operators.activation import engram_gate

engram_gate(residual, key_value, query_weight, key_weight, eps, clamp_value,
            *, query=None, input_ids=None, image_token_id=None, impl="auto")
```

## Description

For each token and residual copy, compute a weighted dot product between its query and key. Divide by the two RMS values and the square root of the width. Take the square root of the clamped absolute score, restore its sign, then apply a sigmoid. Add the shared value times that gate to the original residual. Each copy has its own normalization and gate. Image tokens keep their residual unchanged.

## Parameters and return values

All tensors must be contiguous and on the same device. `T`, `C` and `D` denote tokens, copies and width. `C` is positive and `D` is a multiple of 1024 from 1024 through 8192.

| Parameter | Type and shape | Meaning |
| --- | --- | --- |
| `residual` | BF16 `[T, C, D]` | Original residual, also the default query. |
| `key_value` | BF16 `[T, (C+1)*D]` | One key per copy, then the shared value. |
| `query_weight`, `key_weight` | BF16 or FP32 `[C, D]` | Per-copy gains multiplied in FP32. |
| `eps` | float | Positive value added to each mean square. |
| `clamp_value` | float | Nonnegative lower bound for the absolute score. |
| `query` | FP32 `[T, C, D]` or None | Optional projected query, e.g. `residual.float() @ basis.T`. Does not change the residual basis. |
| `input_ids`, `image_token_id` | int32 or int64 `[T]` and nonnegative int32 scalar | Supply both or neither. Matching rows bypass the gate. |
| `impl` | str | `auto` selects `triton`; `torch_native` is the reference. |

Returns a new BF16 `[T, C, D]` tensor. Inputs are not modified.

## triton backend

One program per token and copy. FP32 reductions use 1024-element tiles. Rounding can differ from an eager reduction. For signed zero, arch22 uses the FP32 sign bit and arch35 uses a numeric comparison with zero.

## torch_native backend

Uses FP32 tensor reductions and the same signed-root convention. Only the final result is rounded to BF16.

## Example

```python
import torch
from sgl_kernel_npu.operators.activation import engram_gate

residual = torch.randn(8, 4, 5120, device="npu", dtype=torch.bfloat16)
key_value = residual.new_ones((8, 5 * 5120))
gain = torch.ones(4, 5120, device=residual.device)
output = engram_gate(residual, key_value, gain, gain, 1e-6, 1e-6)
```
