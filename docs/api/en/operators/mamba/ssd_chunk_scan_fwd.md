# ssd_chunk_scan_fwd

## Hardware Support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Supported | Supported |
| `torch_native` | Supported | Supported |

## Function Signature

`auto` selects `triton`.

```python
from sgl_kernel_npu.operators.mamba import ssd_chunk_scan_fwd


def ssd_chunk_scan_fwd(
    cb, x, dt, dA_cumsum, C, states, D=None, z=None, seq_idx=None,
    chunk_indices=None, chunk_offsets=None, initial_states=None,
    out=None, *, impl="auto",
): ...
```

## Description

Adds the decayed prior-state term `C @ prev_state` and the within-chunk causal sum `Σ(cb[m,k] × exp(dA[m]-dA[k]) × dt[k] × x[k])`. Cast the prior state to `C.dtype` and scaled cb to `x.dtype`, with FP32 accumulation. Optionally add `D × x` and apply `SiLU(z)`.

Packed warm prefill reads request IDs from `seq_idx` and uses `chunk_indices` and `chunk_offsets` to select each request's initial state at its start. Packed cold prefill masks cross-request carry with `seq_idx`. Dense prefill uses the chunk-entry states from state passing. If `seq_idx` and chunk metadata are absent, `initial_states` is ignored.

## Parameters and return value

Place tensors on one device. `Q = ceil(L/K)` and `G` divides `H`. The entry point makes the innermost dimensions of x, C, D, and z contiguous when needed.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `cb` | Tensor | Required | FP32 C×B blocks `[Bsz, Q, G, K, K]` with cross-request terms already masked in packed mode. |
| `x` | Tensor | Required | Floating-point inputs `[Bsz, L, H, P]`. |
| `dt`, `dA_cumsum` | Tensor | Required | FP32 steps and cumulative decay `[Bsz, H, Q, K]`. |
| `C` | Tensor | Required | Floating-point coefficients `[Bsz, L, G, N]`. |
| `states` | Tensor | Required | Floating-point chunk-entry states `[Bsz, Q, H, P, N]` from state passing. |
| `D` | Tensor | `None` | Floating-point residual coefficients `[H]` or `[H, P]`. |
| `z` | Tensor | `None` | Floating-point gate shaped like x. |
| `seq_idx` | Tensor | `None` | Integer request labels `[Bsz, L]` for packed rows. Required for packed warm prefill. |
| `chunk_indices`, `chunk_offsets` | Tensor | `None` | Paired 1-D integer physical chunk IDs and offsets. Required for packed warm prefill. |
| `initial_states` | Tensor | `None` | Floating-point per-request initial states `[R, H, P, N]` for a single packed batch row. For dense prefill, pass the chunk-entry states produced by state passing in `states`. |
| `out` | Tensor | `None` | Required preallocated floating-point output shaped like x. It must be on the same device as x, writable, and non-overlapping. For Triton, the last dimension must have stride 1; outer dimensions may be strided, including padded views. |
| `impl` | str | `"auto"` | Select `"auto"`, `"triton"`, or `"torch_native"`. |

| Result | Type | Description |
| --- | --- | --- |
| result | Tensor or `None` | Writes `out` in place. With z, returns a pre-gate tensor with the shape and dtype of x. Otherwise returns `None`. |

## Triton backend

The Triton wrapper makes pseudo-chunk indices and offsets contiguous when needed. Packed scan reads request labels and pseudo-chunk metadata on the device.

## Torch-native backend

Computes decay, causal masking, casts, and gating per chunk in PyTorch.

## Example

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.mamba import ssd_chunk_scan_fwd

device = "npu"
B, L, H, G, P, N, K = 1, 3, 2, 1, 32, 16, 128
x = torch.ones(B, L, H, P, device=device, dtype=torch.bfloat16)
dt = torch.ones(B, H, 1, K, device=device, dtype=torch.float32)
dA_cumsum = torch.zeros_like(dt)
cb = torch.ones(B, 1, G, K, K, device=device, dtype=torch.float32)
C = torch.ones(B, L, G, N, device=device, dtype=x.dtype)
states = torch.zeros(B, 1, H, P, N, device=device, dtype=torch.float32)
out = torch.empty_like(x)
ssd_chunk_scan_fwd(cb, x, dt, dA_cumsum, C, states, out=out, impl="triton")
```
