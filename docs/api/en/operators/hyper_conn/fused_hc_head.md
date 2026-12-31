# fused_hc_head

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` / `auto` | Supported | Supported |
| `torch_native` | Supported | Supported |

`auto` selects `triton`. All tensor arguments must be on the same NPU device.

## Signature

```python
from sgl_kernel_npu.operators.hyper_conn import fused_hc_head

def fused_hc_head(
    x,
    hc_fn,
    hc_scale,
    hc_base,
    norm_eps,
    hc_eps,
    eps_outside_sqrt=False,
    *,
    impl="auto",
): ...
```

## Description

Fuses the HC Head RMS statistics, linear projection, sigmoid gate, and `M`-stream residual reduction into one call. With `T` tokens, `M` streams, hidden size `D`, and `K = M * D`:

```text
flat     = x.reshape(T, K).float()
mean_sq  = sum(flat * flat, dim=-1) / K
inv_rms  = 1 / (sqrt(mean_sq) + norm_eps)      # eps_outside_sqrt=True
inv_rms  = rsqrt(mean_sq + norm_eps)           # eps_outside_sqrt=False
mix      = flat @ hc_fn.T * inv_rms
gate     = sigmoid(mix * hc_scale + hc_base) + hc_eps
y        = sum_m gate[t, m] * x[t, m, d]
```

The weighted sum uses the **original x**, not the normalized values. Projection, RMS statistics, gates, and reduction are FP32; only the result is cast back to `x.dtype`. `eps_outside_sqrt` distinguishes ERNIE 5.5 Flash (`True`) from DeepSeek V4 (`False`).

## Parameters and return value

The tables describe the public calling convention and validation requirements.

| Parameter | Type | Shape | Dtype | Default | Description and constraints |
| --- | --- | --- | --- | --- | --- |
| `x` | `torch.Tensor` | `[T, M, D]` | `torch.bfloat16`, `torch.float16` | Required | Contiguous residual streams on an NPU, with `1 <= M <= 64` and `D >= 1`. |
| `hc_fn` | `torch.Tensor` | `[M, M * D]` | `torch.float32` | Required | Contiguous projection matrix, pre-transposed by SGLang weight loading; on the same device as `x`. |
| `hc_scale` | `torch.Tensor` | `[1]` | `torch.float32` | Required | Contiguous shared gate scalar on the same device as `x`; any other shape, including 0-D or `[1, 1, 1]`, is rejected. |
| `hc_base` | `torch.Tensor` | `[M]` | `torch.float32` | Required | Contiguous per-stream gate bias on the same device as `x`. |
| `norm_eps` | `float` | — | — | Required | Finite positive RMS epsilon. |
| `hc_eps` | `float` | — | — | Required | Finite non-negative offset added after the sigmoid. |
| `eps_outside_sqrt` | `bool` | — | — | `False` | `True` places `norm_eps` outside the square root. |
| `impl` | `str` | — | — | `"auto"` | Keyword-only; accepts `"auto"`, `"triton"`, or `"torch_native"`. `auto` selects `triton`. |

| Return value | Type | Shape | Dtype | Description and constraints |
| --- | --- | --- | --- | --- |
| `y` | `torch.Tensor` | `[T, D]` | `x.dtype` | Newly allocated contiguous tensor on the same NPU device as `x`. |

Inputs are not modified; `T=0` returns an empty `[0, D]` tensor. Validation rejects non-tensor arguments and invalid scalar types (such as non-real/boolean epsilons or non-boolean `eps_outside_sqrt`) with `TypeError`, and rejects invalid shapes, dtypes, non-NPU or mismatched devices, non-contiguous tensors, and non-finite/out-of-range epsilon values with `ValueError` before any backend runs.

## triton backend

One program per token with two passes: pass 1 tiles the flattened row by `BLOCK_K` to accumulate the square sum and the `M` projections; pass 2 tiles `D` by `BLOCK_D` and reduces the original streams in FP32. Tile sizes are derived from the power-of-two `M` block so each live `M x BLOCK_K` (pass 1) and `M x BLOCK_D` (pass 2) FP32 tile stays within a 16384-element budget; for `M=4` this selects the 4096/1024 split, while larger `M` uses smaller tiles. `M` is capped at 64 by validation to keep the per-stream gate vector and tiles bounded. The 64-bit `hc_fn` row bases and pass-2 residual stream bases are computed outside the tile loops, and `hc_fn` is never loaded whole into UB. `norm_eps` and `hc_eps` are runtime kernel arguments (`do_not_specialize`), so changing epsilon values does not trigger recompilation; `eps_outside_sqrt`, `M`, and `D` are specialized. FP fusion is disabled to preserve FP32 intermediate semantics. Graph capture/replay is supported.

## torch_native backend

Independent, fully tensorized PyTorch implementation; it does not call the Triton kernel.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.hyper_conn import fused_hc_head

T, M, D = 8, 4, 4096
x = torch.randn(T, M, D, dtype=torch.bfloat16, device="npu")
hc_fn = torch.randn(M, M * D, dtype=torch.float32, device="npu") / (M * D) ** 0.5
hc_scale = torch.ones(1, dtype=torch.float32, device="npu")
hc_base = torch.zeros(M, dtype=torch.float32, device="npu")
y = fused_hc_head(
    x, hc_fn, hc_scale, hc_base,
    norm_eps=1e-6, hc_eps=1e-6, eps_outside_sqrt=True,
    impl="auto",  # Default auto selects Triton
)
```
