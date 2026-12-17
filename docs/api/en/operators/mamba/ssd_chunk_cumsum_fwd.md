# ssd_chunk_cumsum_fwd

Transform the token step sizes and compute the cumulative state decay used by Mamba2 SSD.

## Hardware Support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Supported | Supported |
| `torch_native` | Supported | Supported |

## Function Signature

```python
from sgl_kernel_npu.operators.mamba import ssd_chunk_cumsum_fwd


def ssd_chunk_cumsum_fwd(
    dt,
    A,
    chunk_size,
    dt_bias=None,
    dt_softplus=False,
    dt_limit=(0.0, float("inf")),
    *,
    impl="auto",
): ...
```

`auto` selects Triton.

## Description

Compute `u = clamp(softplus(dt + dt_bias), lo, hi)` in FP32. Apply softplus only when enabled. For each head and physical chunk, return the prefix sum of `A * u`. Padded tokens have zero `u`, so the prefix sum stays at the final valid token's value.

## Parameters

Tensors reside on the same NPU. Ordinary strided views are supported.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `dt` | floating Tensor | required | `[B, L, H]` token step sizes |
| `A` | floating Tensor | required | `[H]` state decay coefficients |
| `chunk_size` | int | required | Positive chunk length `K`. Triton (including `auto`) requires `K <= 512`. Non-power-of-two lengths such as 96 are supported. |
| `dt_bias` | floating Tensor | `None` | `[H]` bias applied before softplus |
| `dt_softplus` | bool | `False` | Enable FP32 softplus with threshold 20 |
| `dt_limit` | pair of floats | `(0.0, +inf)` | Lower and upper clamp bounds |
| `impl` | str | `auto` | `auto`, `triton`, or `torch_native` |

## Return values

| Return | Shape and type | Description |
| --- | --- | --- |
| `dA_cumsum` | `[B, H, C, K]` FP32 | Cumulative decay |
| `dt_out` | `[B, H, C, K]` FP32 | Transformed step sizes |

## Triton backend

Uses a power-of-two token tile and masks stores beyond the logical chunk length.

## Torch-native backend

Uses PyTorch softplus, padding and cumsum on the input device.

## Example

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.mamba import ssd_chunk_cumsum_fwd

dt = torch.ones(1, 129, 4, device="npu", dtype=torch.bfloat16)
A = -torch.ones(4, device="npu", dtype=torch.float32)
dA, dt_out = ssd_chunk_cumsum_fwd(dt, A, 128, dt_softplus=True, impl="triton")
```
