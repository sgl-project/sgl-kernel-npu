# selective_state_update

## Hardware Support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Supported | Unsupported |
| `torch_native` | Supported | Unsupported |

## Function Signature

`auto` selects `triton`.

```python
from sgl_kernel_npu.operators.mamba import selective_state_update


def selective_state_update(
    state, x, dt, A, B, C, D=None, z=None, dt_bias=None, dt_softplus=False,
    state_batch_indices=None, pad_slot_id=-1, out=None, disable_state_update=False,
    intermediate_states_buffer=None, cache_steps=None, retrieve_parent_token=None,
    intermediate_state_indices=None, *, impl="auto",
): ...
```

## Description

For each token, compute `s = s × exp(A × dt) + x × dt × B` in FP32, then reduce
`y = sum(s × C)`. Optionally add `x × D` and apply the `SiLU(z)` gate.
Apply optional `dt_bias` and softplus before the recurrence. Cast outputs and state to their destination dtypes.

With no map, use the first `Bsz` persistent slots. Padding and out-of-range persistent slots compute output from zero state and skip writes to both pools. An invalid intermediate slot skips its snapshot. Valid writable slots must be disjoint in a call.

## Parameters and return value

Place all tensors on the same device. `H` is the head count, `P` the head dimension, `N` the state dimension, and `G` the B/C group count. `G` divides `H`. For x, dt, z, and out, 3-D inputs are `[Bsz, H, P]` (T=1) and 2-D inputs are `[Bsz, P]` (T=H=1). B and C follow the same rule with `[Bsz, G, N]` and `[Bsz, N]`. For T > 1, keep all four axes even with a single head or group. Triton supports common strided layouts and zero-stride broadcasts of `A/dt/D/dt_bias`.

The head count and both head and state dimensions must be positive. For a single head, `state` may use `[slots, P, N]`, `A` may use `[P, N]`, and `D` and `dt_bias` may use `[P]`.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `state` | Tensor | Required | FP32 or BF16 persistent pool `[slots, H, P, N]`, updated in place when enabled. |
| `x`, `dt` | Tensor | Required | Floating-point inputs and steps `[Bsz, T, H, P]`. |
| `A` | Tensor | Required | FP32 decay coefficients `[H, P, N]`. |
| `B`, `C` | Tensor | Required | Floating-point coefficients `[Bsz, T, G, N]`. Each group serves `H/G` consecutive heads. |
| `D` | Tensor | `None` | Floating-point residual coefficients `[H, P]`. |
| `z` | Tensor | `None` | Floating-point gate, shaped like `x`. |
| `dt_bias` | Tensor | `None` | Floating-point step bias `[H, P]`. |
| `dt_softplus` | bool | `False` | Apply softplus to the biased step. |
| `state_batch_indices` | Tensor | `None` | `int32` or `int64` persistent slot map `[Bsz]`. Strided views are supported. |
| `pad_slot_id` | int | `-1` | Padding slot marker. |
| `out` | Tensor | `None` | Required preallocated floating-point output, shaped like `x`. |
| `disable_state_update` | bool | `False` | Preserve persistent state during MTP verification. |
| `intermediate_states_buffer` | Tensor | `None` | Contiguous floating-point snapshot pool `[slots, cache_steps, H, P, N]`. A persistent slot map is required for snapshots. |
| `cache_steps` | int | `None` | Snapshot capacity. Required with a snapshot pool and at least `T`. |
| `retrieve_parent_token` | Tensor | `None` | `int32` or `int64` parent indices `[Bsz, T]` for `torch_native`. Requires a snapshot pool and persistent slot map. After the root, a nonnegative index refers to an earlier step and a negative value keeps the working state. |
| `intermediate_state_indices` | Tensor | `None` | `int32` or `int64` snapshot slot map `[Bsz]`. Defaults to the persistent slot map. |
| `impl` | str | `"auto"` | Select `"auto"`, `"triton"`, or `"torch_native"`. |

| Result | Type | Description |
| --- | --- | --- |
| — | `None` | Writes `out`, the optional snapshot pool, and persistent state when enabled. |

## Triton backend

Fuses the per-token recurrence on NPU. Fixed-shape NPU Graph replay can update the slot map. Tree drafts require an upstream fallback or `torch_native` for parent-step indices.

## Torch-native backend

Computes the FP32 reference recurrence step by step in PyTorch. Parent-step indices require a valid snapshot pool and previously generated parent snapshots.

## Example

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.mamba import selective_state_update

device = "npu"
state = torch.zeros(2, 2, 16, 16, device=device, dtype=torch.float32)
x = torch.ones(1, 2, 16, device=device, dtype=torch.bfloat16)
dt = torch.ones_like(x, dtype=torch.float32)
A = -torch.ones(2, 16, 16, device=device, dtype=torch.float32)
B = C = torch.ones(1, 1, 16, device=device, dtype=torch.bfloat16)
slots = torch.tensor([1], device=device, dtype=torch.int32)
out = torch.empty_like(x)

selective_state_update(state, x, dt, A, B, C, state_batch_indices=slots, out=out, impl="triton")
```
