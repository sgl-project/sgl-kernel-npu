# merge_routed_experts_

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Supported | Not verified |
| `torch_native` | Supported | Not verified |

## Signature

```python
from sgl_kernel_npu.operators.moe import merge_routed_experts_

merge_routed_experts_(shared, routed, scale, *, impl="auto")
```

## Description

Apply an outstanding routed scaling factor and accumulate into the shared expert output. The factor, product and final sum are each rounded to BF16. This is not an FP32 fused multiply-add. Do not scale twice if the router already incorporated the factor into its weights.

## Parameters and return values

| Parameter | Type and shape | Meaning |
| --- | --- | --- |
| `shared` | BF16 `[tokens, hidden]` | Writable, contiguous matrix with fewer than 2^31 elements. |
| `routed` | BF16 `[tokens, hidden]` | Contiguous matrix on the same device, not overlapping `shared`. |
| `scale` | float | Finite host scalar in BF16 range, fixed during graph replay. |
| `impl` | str | `auto` selects `triton`; `torch_native` is the reference. |

Returns `None`. Only `shared` is modified. Inference only; an empty input launches no device work.

## triton backend

Loads the two inputs once and rounds the scaled routed contribution before the addition. Does not allocate a temporary output.

## torch_native backend

Multiplies by the BF16-rounded factor and adds the BF16 product in place.

## Example

```python
import torch
from sgl_kernel_npu.operators.moe import merge_routed_experts_

shared = torch.ones((8, 4096), device="npu", dtype=torch.bfloat16)
routed = torch.full_like(shared, 2)
merge_routed_experts_(shared, routed, 2.5)
assert shared[0, 0].item() == 6
```
