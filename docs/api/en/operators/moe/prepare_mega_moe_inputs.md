# prepare_mega_moe_inputs

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Supported | Not verified |
| `torch_native` | Supported | Not verified |

## Signature

```python
from sgl_kernel_npu.operators.moe import prepare_mega_moe_inputs

prepare_mega_moe_inputs(hidden_states, topk_ids, topk_weights, *, capacity=None, weight_scale=1.0, impl="auto")
```

## Description

Prepare activations and routing metadata before calling `mega_moe`. No communication is performed. A row is active if **all** of its IDs are nonnegative and **any** of its unscaled weights is nonzero. Replace all IDs on inactive or added rows with `0..top_k-1` and set their weights to zero. The caller must provide valid, distinct expert IDs for active rows and at least `top_k` experts.

## Parameters and return values

All input matrices must share a device and have unit inner stride. Gaps between rows are allowed.

| Parameter | Type and shape | Meaning |
| --- | --- | --- |
| `hidden_states` | BF16 `[tokens, hidden]` | Input activations, hidden width 1 to 16384. |
| `topk_ids` | int32 or int64 `[tokens, top_k]` | IDs must fit in int32. `top_k` ranges from 1 to 16. |
| `topk_weights` | BF16, FP16 or FP32 `[tokens, top_k]` | Routing weights. |
| `capacity` | int or None | Output rows for the active-mask layout. Must cover all tokens. Omit for local rows. Both modes support 1 to 4096 output rows. |
| `weight_scale` | float | Finite FP32 multiplier applied once. Leave at 1.0 if the gate already scales the weights. |
| `impl` | str | `auto` selects `triton`. Use `torch_native` for the reference. |

Returns contiguous BF16 activations, int32 IDs, FP32 weights and a mask or `None`. Inputs are not modified.

- **Capacity layout:** return `capacity` rows and an int8 vector with 1 for active rows. Preserve input activations even on inactive rows. Zero added activations. The returned activations may alias the input if no padding or layout conversion is needed.
- **Local layout:** return `max(tokens, 1)` rows, zero inactive activations and return `None` instead of a mask. An empty rank receives a single dummy row so that it can join the collective.

## triton backend

One launch sanitizes routes and writes the optional mask and activations for nonempty input. For a full contiguous capacity buffer it skips the activation copy. Empty input creates dummy rows directly.

## torch_native backend

Computes activity by row reductions, replaces inactive routes with `where` and pads tensors as required.

## Example

```python
import torch
from sgl_kernel_npu.operators.moe import prepare_mega_moe_inputs

states = torch.ones(2, 4096, device="npu", dtype=torch.bfloat16)
ids = torch.tensor([[3, 4], [5, -1]], device=states.device)
weights = torch.ones(2, 2, device=states.device)
activations, routes, scores, mask = prepare_mega_moe_inputs(states, ids, weights, capacity=4)
assert mask.tolist() == [1, 0, 0, 0]
```
