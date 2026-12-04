# ssd_chunk_scan_fwd

## Hardware support

| Implementation | arch22 |
| --- | --- |
| `triton` | Supported |
| `torch_native` | Supported |

## Signature

`auto` selects `triton`.

```python
from sgl_kernel_npu.operators.mamba import ssd_chunk_scan_fwd


def ssd_chunk_scan_fwd(
    cb, x, dt, dA_cumsum, C, states, D=None, z=None, seq_idx=None,
    chunk_indices=None, chunk_offsets=None, initial_states=None,
    out=None, cu_seqlens=None, *, impl="auto",
): ...
```

## Description

Adds the decayed prior-state term `C @ prev_state` and the within-chunk causal sum `Σ(cb[m,k] × exp(dA[m]-dA[k]) × dt[k] × x[k])`. Cast the prior state to `C.dtype` and scaled cb to `x.dtype`, with FP32 accumulation. Optionally add `D × x` and apply `SiLU(z)`.

For a single packed batch row with pseudo-chunk metadata, both backends use `cu_seqlens` to identify request boundaries. The first request uses its chunk-entry state from `states`. Each later nonempty request starts from its matching initial state when provided, or skips the inter-chunk term for a cold start. `seq_idx` is optional on this path.

## Parameters and return value

Place tensors on one device. `Q = ceil(L/K)` and `G` divides `H`. The entry point makes the innermost dimensions of x, C, and z contiguous when needed.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `cb` | Tensor | Required | FP32 C×B blocks `[Bsz, Q, G, K, K]` with cross-request terms already masked in packed mode. |
| `x` | Tensor | Required | Floating-point inputs `[Bsz, L, H, P]`. |
| `dt`, `dA_cumsum` | Tensor | Required | FP32 steps and cumulative decay `[Bsz, H, Q, K]`. |
| `C` | Tensor | Required | Floating-point coefficients `[Bsz, L, G, N]`. |
| `states` | Tensor | Required | Floating-point chunk-entry states `[Bsz, Q, H, P, N]` from state passing. |
| `D` | Tensor | `None` | Floating-point residual coefficients `[H]` or `[H, P]`. |
| `z` | Tensor | `None` | Floating-point gate shaped like x. |
| `seq_idx` | Tensor | `None` | Integer request labels `[Bsz, L]` for packed rows. Required for warm prefixes when `cu_seqlens` is omitted. |
| `chunk_indices`, `chunk_offsets` | Tensor | `None` | Paired 1-D integer physical chunk IDs and offsets. Required for packed warm prefill. |
| `initial_states` | Tensor | `None` | Floating-point per-request initial states `[R, H, P, N]` for a single packed batch row. For dense prefill, pass the chunk-entry states produced by state passing in `states`. |
| `out` | Tensor | `None` | Required preallocated floating-point output shaped like x. It must be on the same device as x, writable, and non-overlapping. Padded views with the same logical shape are supported. |
| `cu_seqlens` | Tensor | `None` | Integer request boundaries `[R+1]`. Enables the parameterized path with pseudo-chunk metadata. |
| `impl` | str | `"auto"` | Select `"auto"`, `"triton"`, or `"torch_native"`. |

| Result | Type | Description |
| --- | --- | --- |
| result | Tensor or `None` | Writes `out` in place. With z, returns a pre-gate tensor with the shape and dtype of x. Otherwise returns `None`. |

## Triton backend

The Triton wrapper makes pseudo-chunk indices and offsets contiguous when needed. The parameterized path reads packed metadata on the host. Device metadata may introduce a D2H synchronization. This path is verified in eager execution.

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
