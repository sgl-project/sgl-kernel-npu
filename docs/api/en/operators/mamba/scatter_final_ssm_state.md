# scatter_final_ssm_state

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Supported | Unverified |
| `torch_native` | Supported | Unverified |

## Signature

`auto` selects `triton`.

```python
from sgl_kernel_npu.operators.mamba import scatter_final_ssm_state


def scatter_final_ssm_state(
    ssm_states,
    final_state,
    source_indices,
    *,
    impl="auto"
): ...
```

## Description

Scatters `[N, H, V, K]` final recurrent states into `ssm_states[source_indices]` in place, honoring real destination and source strides (including transposed `(-1, -2)` views) and casting `final_state` to `ssm_states.dtype`. Negative entries in `source_indices` are skipped on device so prefill avoids per-layer `nonzero()` D2H stream synchronizations and remains graph-capture safe.

## Parameters and return value

All tensors must be on the same device; the `triton` backend requires NPU tensors.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `ssm_states` | Tensor | `Required` | Writable `float16`/`bfloat16`/`float32` `[pool, H, V, K]` persistent state pool. |
| `final_state` | Tensor | `Required` | `float16`/`bfloat16`/`float32` `[N, H, V, K]` final recurrent states from prefill/extend. |
| `source_indices` | Tensor | `Required` | `int32` or `int64` `[N]` destination slot indices; negative entries skip that sequence. Non-negative entries must be distinct among active sequences and within `[0, pool)`. |
| `impl` | str | `'auto'` | `auto` selects `triton`; explicit backend selection. |

| Return | Type | Description |
| --- | --- | --- |
| result | Tensor | The original `ssm_states` tensor, updated in place. |

## triton backend

- Checks `source_indices[seq_id] < 0` on device without `nonzero()` D2H synchronization.
- Specializes contiguous and transposed `(-1, -2)` `(V, K)` layouts for coalesced memory access and falls back to a general strided 2D kernel for arbitrary layouts.

## torch_native backend

- Filters negative slots with `nonzero()`, gathers active entries with `index_select()`, casts to `ssm_states.dtype`, and commits via `index_copy_()`.

## Example

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.mamba import scatter_final_ssm_state

pool = torch.zeros(16, 4, 128, 128, device="npu", dtype=torch.bfloat16).transpose(-1, -2)
final_state = torch.randn(2, 4, 128, 128, device="npu", dtype=torch.float32)
slots = torch.tensor([3, -1], device="npu", dtype=torch.int64)
scatter_final_ssm_state(pool, final_state, slots, impl="triton")
```
