# ssd_state_passing_fwd

Propagate recurrent states between physical chunks of Mamba2 SSD prefill.

## Hardware Support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Supported | Unsupported |
| `torch_native` | Supported | Unsupported |

## Function Signature

```python
from sgl_kernel_npu.operators.mamba import ssd_state_passing_fwd

def ssd_state_passing_fwd(
    states, dA_cumsum, initial_states=None, seq_idx=None, chunk_size=None,
    out_dtype=None, is_cont_batched=False, chunk_offsets=None, *, impl="auto",
): ...
```

`auto` selects Triton.

## Description

For each chunk, record the incoming state and update it with `exp(decay) * incoming + states[chunk]` in FP32. Ordinary batches use zero or per-row initial states. For packed cold starts, a change in the request at the chunk tail resets the carried contribution. For packed warm starts, use the tail request's initial state and subtract the prefix decay before its start inside the chunk. Scan uses the per-request initial state at packed request heads.

## Parameters

Tensors reside on the same NPU. Ordinary strided views are supported.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `states` | floating Tensor | required | `[B, C, H, D]` chunk contributions, where `D = headdim * dstate` |
| `dA_cumsum` | FP32 Tensor | required | `[B, H, C, K]` prefix decay, with padding held at the last token's value |
| `initial_states` | floating Tensor | `None` | `[B, H, D]` for dense or `[R, H, D]` for a single packed row |
| `seq_idx` | integer Tensor | `None` | `[B, L]`. Packed request IDs are nondecreasing and may skip empty requests. |
| `chunk_size` | int | `None` | Inferred from `dA_cumsum.shape[-1]` when omitted |
| `out_dtype` | torch.dtype | `None` | Entry-state dtype, defaults to `states.dtype` |
| `is_cont_batched` | bool | `False` | Enable packed interpretation of initial states |
| `chunk_offsets` | integer Tensor | `None` | 1-D logical-chunk start offsets within each physical chunk. Required for packed warm starts to match the SGLang API. Both backends derive the offsets from `seq_idx`. |
| `impl` | str | `auto` | `auto`, `triton`, or `torch_native` |

## Return values

| Return | Shape and type | Description |
| --- | --- | --- |
| `entry_states` | `[B, C, H, D]` | Incoming states in `out_dtype` or `states.dtype` |
| `final_states` | `[B, H, D]` FP32 | State after the last chunk |

## Triton backend

Runs a recurrence for each head and state tile. Finds the tail request's start from token IDs in packed warm calls.

## Torch-native backend

Uses PyTorch to compute the recurrence and derives packed boundaries independently from request IDs.

## Example

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.mamba import ssd_state_passing_fwd

states = torch.ones(1, 2, 4, 64, device="npu", dtype=torch.bfloat16)
dA = -torch.ones(1, 4, 2, 128, device="npu", dtype=torch.float32)
entry, final = ssd_state_passing_fwd(states, dA, impl="triton")
```
