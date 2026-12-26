# move_intermediate_cache

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Supported | Supported |
| `torch_native` | Supported | Supported |

## Signature

`auto` selects `triton`.

```python
from sgl_kernel_npu.operators.mamba import move_intermediate_cache


def move_intermediate_cache(
    ssm_states,
    intermediate_state_cache,
    dst_indices_tensor,
    src_indices_tensor,
    last_steps_tensor,
    h_block_size=2,
    *,
    track_indices_tensor=None,
    track_steps_tensor=None,
    impl="auto"
): ...
```

## Description

Copies each selected speculative snapshot into the persistent SSM cache across all layers. A negative last step skips only the main write. Within each head this interface copies physical contiguous V*K storage; use move_intermediate_cache_kda for a logically transposed destination.

Supply both track tensors together to commit a second snapshot from the same source slot. The two steps are independent. Within one request, if both writes target the same slot, the checkpoint write runs last. Across requests, all written slots must be distinct, including main and checkpoint destinations.

When the batch leaves vector cores available, Triton distributes each request's layers across multiple programs. Each program copies a disjoint set of layers. Larger batches use one program per request.

## Parameters and return value

All tensors must be on the same NPU device.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `ssm_states` | Tensor | `Required` | Writable floating [layers,pool,H,V,K] persistent state. |
| `intermediate_state_cache` | Tensor | `Required` | Floating [layers,pool,steps,H,V,K], contiguous inside H/V/K. |
| `dst_indices_tensor` | Tensor | `Required` | Integer [requests] destination slots, distinct for concurrent requests. |
| `src_indices_tensor` | Tensor | `Required` | Integer [requests] source slots. |
| `last_steps_tensor` | Tensor | `Required` | Integer [requests] snapshot step; negative skips the main write. |
| `h_block_size` | int | `2` | Head tiling size; does not change mathematical results. |
| `track_indices_tensor` | Tensor or None | `None` | Integer [requests] checkpoint slots, distinct from other requests' main and checkpoint slots. |
| `track_steps_tensor` | Tensor or None | `None` | Integer [requests] checkpoint steps. Negative values skip only checkpoint writes. |
| `impl` | str | `'auto'` | auto selects triton; explicit backend selection. |

| Return | Type | Description |
| --- | --- | --- |
| result | Tensor | The original ssm_states tensor, updated in place. |

## triton backend

- Fuses both writes in one launch and reads each source tile once for equal nonnegative steps.
- Copies the selected snapshot by layer and request in physical V/K order within each head.

## torch_native backend

- Applies separate step masks and writes the main snapshot before the checkpoint.
- Filters requests with a valid-step mask and gathers the selected layers, slots, and steps using PyTorch indexing.
- Writes through an `as_strided` view of each head’s physical V/K storage.

## Example

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.mamba import move_intermediate_cache

state = torch.zeros(2, 4, 2, 128, 128, device="npu", dtype=torch.bfloat16)
snapshots = torch.randn(2, 4, 3, 2, 128, 128, device="npu", dtype=state.dtype)
slot = torch.tensor([1], device="npu", dtype=torch.int32)
step = torch.tensor([2], device="npu", dtype=torch.int32)
move_intermediate_cache(state, snapshots, slot, slot, step, impl="triton")
```
