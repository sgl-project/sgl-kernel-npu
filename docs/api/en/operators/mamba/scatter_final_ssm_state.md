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

Scatters `[N, H, V, K]` final recurrent states into `ssm_states[source_indices]` in place, honoring real destination and source strides (including transposed `(-1, -2)` views) and casting `final_state` to `ssm_states.dtype`. Negative entries in `source_indices` skip that sequence; use the `triton` backend (default for `auto`) to skip them on device without per-layer `nonzero()` D2H stream synchronizations and to stay graph-capture safe.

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

- Checks `source_indices[seq_id] < 0` on device without `nonzero()` D2H stream synchronizations, keeping the operator graph-capture safe.
- Uses a coalesced 1D fast path for contiguous `(H, V, K)` pools and falls back to a V/K-tiled 2D strided kernel for transposed or arbitrary layouts.

## torch_native backend

- Filters negative slots with `nonzero()`, gathers active entries with `index_select()`, casts to `ssm_states.dtype`, and commits via `index_copy_()`.
- Use the Triton implementation for NPU graph capture and sync-free prefill because PyTorch `nonzero()` index selection has a data-dependent output size and triggers a D2H stream synchronization.

## Example

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.mamba import scatter_final_ssm_state

pool = torch.zeros(16, 4, 128, 128, device="npu", dtype=torch.bfloat16)
final_state = torch.randn(2, 4, 128, 128, device="npu", dtype=torch.float32)
slots = torch.tensor([3, -1], device="npu", dtype=torch.int64)
scatter_final_ssm_state(pool, final_state, slots, impl="triton")
```
