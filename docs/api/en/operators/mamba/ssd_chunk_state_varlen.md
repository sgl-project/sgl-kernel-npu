# ssd_chunk_state_varlen

## Hardware Support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Supported | Supported |
| `torch_native` | Supported | Supported |

## Function Signature

`auto` selects `triton`.

```python
from sgl_kernel_npu.operators.mamba import ssd_chunk_state_varlen


def ssd_chunk_state_varlen(
    B, x, dt, dA_cumsum, cu_seqlens, chunk_states, initial_states=None, *, impl="auto"
): ...
```

## Description

Reconstructs the final state for each `[start, end)` interval. Computes the tail-chunk `xᵀ @ (B × decay × dt)` and adds the decayed boundary state. A multi-chunk interval uses the last chunk's entry state. An interval contained in its tail chunk uses the optional request initial state. Cast scaled B to `x.dtype` and accumulate in FP32. Empty and reversed intervals produce zero state; other bounds must be valid.

## Parameters and return value

Place tensors on one device. Tokens are packed without a batch dimension and `G` divides `H`. The entry point makes the innermost dimensions of x and B contiguous when needed. For tracking points, flatten interleaved start/end pairs and select `[::2]` from the result.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `B` | Tensor | Required | Floating-point coefficients `[L, G, N]`. |
| `x` | Tensor | Required | Floating-point inputs `[L, H, P]`. |
| `dt`, `dA_cumsum` | Tensor | Required | FP32 steps and cumulative decay `[H, Q, K]`. |
| `cu_seqlens` | Tensor | Required | Integer interval boundaries `[R+1]`. |
| `chunk_states` | Tensor | Required | Floating-point chunk-entry states `[Q, H, P, N]`. |
| `initial_states` | Tensor | `None` | Floating-point per-interval initial state `[R, H, P, N]`. Its dtype may differ from chunk_states. |
| `impl` | str | `"auto"` | Select `"auto"`, `"triton"`, or `"torch_native"`. |

| Result | Type | Description |
| --- | --- | --- |
| result | Tensor | Newly allocated final states `[R, H, P, N]` with the dtype of chunk_states. |

## Triton backend

Checks interval boundaries on NPU and fuses scaling, matrix multiplication, and boundary-state accumulation.

## Torch-native backend

Computes the tail-chunk contribution in PyTorch and reads interval boundaries on the host.

## Example

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.mamba import ssd_chunk_state_varlen

device = "npu"
B, L, H, G, P, N, K = 1, 3, 2, 1, 32, 16, 128
x = torch.ones(B, L, H, P, device=device, dtype=torch.bfloat16)
dt = torch.ones(B, H, 1, K, device=device, dtype=torch.float32)
dA_cumsum = torch.zeros_like(dt)
coeff = torch.ones(L, G, N, device=device, dtype=x.dtype)
cu = torch.tensor([0, L], device=device, dtype=torch.int32)
chunk_states = torch.zeros(1, H, P, N, device=device, dtype=torch.float32)
states = ssd_chunk_state_varlen(
    coeff, x[0], dt[0], dA_cumsum[0], cu, chunk_states, impl="triton"
)
```
