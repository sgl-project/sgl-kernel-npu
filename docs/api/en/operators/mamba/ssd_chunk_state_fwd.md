# ssd_chunk_state_fwd

## Hardware Support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Supported | Supported |
| `torch_native` | Supported | Supported |

## Function Signature

`auto` selects `triton`.

```python
from sgl_kernel_npu.operators.mamba import ssd_chunk_state_fwd


def ssd_chunk_state_fwd(
    B, x, dt, dA_cumsum, seq_idx=None, states=None, states_in_fp32=True, *, impl="auto"
): ...
```

## Description

Computes the SSM contribution of each physical chunk. Scale B by `exp(dA_last - dA_token) × dt_token`, cast to `x.dtype`, and multiply by x with FP32 accumulation. With `seq_idx`, only tokens from the request at the chunk tail contribute. Preserve the cumsum stage's last-value padding for cumulative decay in a partial chunk.

## Parameters and return value

Place tensors on one device. `Q = ceil(L/K)` and `G` divides `H`. The entry point makes the innermost dimensions of x and B contiguous when needed.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `B` | Tensor | Required | Floating-point coefficients `[Bsz, L, G, N]`. |
| `x` | Tensor | Required | Floating-point inputs `[Bsz, L, H, P]`. BF16 is verified. |
| `dt`, `dA_cumsum` | Tensor | Required | FP32 steps and within-chunk cumulative decay `[Bsz, H, Q, K]`. |
| `seq_idx` | Tensor | `None` | Integer request labels `[Bsz, L]`. |
| `states` | Tensor | `None` | Writable FP16, BF16, or FP32 output `[Bsz, Q, H, P, N]` on the same device as `x`. For Triton, the last dimension must have stride 1; outer dimensions may be strided. |
| `states_in_fp32` | bool | `True` | Applies when allocating output. `False` selects `B.dtype`. |
| `impl` | str | `"auto"` | Select `"auto"`, `"triton"`, or `"torch_native"`. |

| Result | Type | Description |
| --- | --- | --- |
| result | Tensor | Shape `[Bsz, Q, H, P, N]`. Returns the supplied `states` if present. |

## Triton backend

Fuses scaling, request masking, and matrix multiplication on NPU. The tile dimensions are selected from the input shape, with a maximum of 128 elements per dimension.

## Torch-native backend

Uses PyTorch to compute each chunk with the same operand casts and accumulation precision.

## Example

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.mamba import ssd_chunk_state_fwd

device = "npu"
B, L, H, G, P, N, K = 1, 3, 2, 1, 32, 16, 128
x = torch.ones(B, L, H, P, device=device, dtype=torch.bfloat16)
dt = torch.ones(B, H, 1, K, device=device, dtype=torch.float32)
dA_cumsum = torch.zeros_like(dt)
coeff = torch.ones(B, L, G, N, device=device, dtype=x.dtype)
states = ssd_chunk_state_fwd(coeff, x, dt, dA_cumsum, impl="triton")
```
