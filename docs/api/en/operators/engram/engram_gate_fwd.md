# engram_gate_fwd

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `tilelang` | Unsupported | Supported |
| `auto` | Supported (uses `torch_native`) | Supported (uses `tilelang` when available) |
| `torch_native` | Supported | Supported |

`auto` selects TileLang-Ascend on arch35 (Ascend 950) when the installed
TileLang build exposes the arch35 SimdVF API and the inputs satisfy the kernel
layout constraints; otherwise it selects `torch_native`. Set
`SGL_NPU_DISABLE_TILELANG=1` to make `auto` skip TileLang and use `torch_native`
(an explicit `impl="tilelang"` is not affected). Explicit `impl="tilelang"`
requires arch35 and the TileLang-Ascend toolchain.

## Signature

```python
from sgl_kernel_npu.operators.engram import engram_gate_fwd

def engram_gate_fwd(
    hidden_states,
    kv,
    weight_xk_fused,
    weight_value,
    eps,
    clamp_value,
    *,
    save_for_backward=True,
    image_token_mask=None,
    inplace=False,
    impl="auto",
):
    ...
```

## Description

Computes the fused Engram gate forward on Ascend 950. Per token and per hc
copy `h` (`0 <= h < 4`), the kernel computes RMS-normalized `x` and key vectors,
the weighted dot product, a signed square root followed by sigmoid, and adds
the gated shared value to `hidden_states`:

```text
rstd_x = rsqrt(mean(x^2) + eps)
rstd_k = rsqrt(mean(k^2) + eps)
raw_dot = sum((x * weight_xk_fused[h]) * k)
dot = raw_dot * (rstd_x * rstd_k) * hidden_size**-0.5
root = sqrt(max(abs(dot), clamp_value))
gate = sigmoid(-root if dot < 0 else root)
out = x + gate * value
```

If `weight_value` is supplied, the shared value is RMS-normalized and scaled by
`weight_value` before the gated add; `rstd_kv` then has shape `[T, 5]` instead
of `[T, 4]`. `image_token_mask` is an optional bool `[T]` mask; rows marked
`True` keep `hidden_states` unchanged. All arithmetic is FP32 and written back to
`hidden_states.dtype`.

## Parameters

| Name | Type | Default | Contract |
| --- | --- | --- | --- |
| `hidden_states` | Tensor | required | Contiguous NPU `[T, 4, D]`, BF16 or FP32; `D % 128 == 0` for TileLang |
| `kv` | Tensor | required | Contiguous NPU BF16 `[T, 5, D]`: one key per hc copy followed by the shared value |
| `weight_xk_fused` | Tensor | required | Contiguous NPU FP32 `[4, D]` pre-fused gate weight |
| `weight_value` | Tensor or None | required | Optional contiguous NPU `[D]` BF16/FP32 value RMSNorm gain |
| `eps` | float | required | Positive finite RMSNorm epsilon |
| `clamp_value` | float | required | Nonnegative finite clamp before signed square root |
| `save_for_backward` | bool | `True` | Return backward intermediates; cannot be combined with `inplace=True` |
| `image_token_mask` | Tensor or None | `None` | Optional bool `[T]` contiguous NPU mask; `True` rows bypass the gate |
| `inplace` | bool | `False` | Write the result into `hidden_states`; not valid with `save_for_backward=True` |
| `impl` | str | `"auto"` | Keyword-only: `"auto"`, `"tilelang"`, or `"torch_native"` |

## Return value

| Name | Type | Contract |
| --- | --- | --- |
| `output` | Tensor | `[T, 4, D]`, same dtype/device as `hidden_states`; aliases `hidden_states` when `inplace=True` |
| `dot` | Tensor or None | `[T, 4]` FP32 raw weighted dot product; `None` when `save_for_backward=False` |
| `gate_score` | Tensor or None | `[T, 4]` FP32 sigmoid gate; `None` when `save_for_backward=False` |
| `rstd_x` | Tensor or None | `[T, 4]` FP32 input RMS inverse; `None` when `save_for_backward=False` |
| `rstd_kv` | Tensor or None | `[T, 4]` or `[T, 5]` FP32 key/value RMS inverse; `None` when `save_for_backward=False` |

## tilelang backend

Uses an Ascend 950 AIV SimdVF kernel with `T.Persistent` task tiling and
multi-stage UB buffering. The kernel supports BF16 or FP32 `hidden_states`,
BF16 `kv`, FP32 `weight_xk_fused`, optional BF16/FP32 `weight_value`, optional
bool `image_token_mask`, `save_for_backward`, and `inplace`. Shapes are
compiled per `(D, eps, clamp_value, dtype, mask/value/inplace flags)` and are
dynamically tiled over `T`, so graph replay needs no per-token recompilation.
Explicit `impl="tilelang"` raises `ValueError` for shapes outside the contract
instead of falling back.

## torch_native backend

Independent PyTorch implementation for accuracy comparison and fallback. It
uses the same input validation contract and supports the same optional
arguments. Use `impl="torch_native"` explicitly to run the reference path.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.engram import engram_gate_fwd

hidden = torch.randn(8, 4, 5120, device="npu", dtype=torch.bfloat16)
kv = torch.randn(8, 5, 5120, device="npu", dtype=torch.bfloat16)
weight = torch.randn(4, 5120, device="npu", dtype=torch.float32)
image_mask = torch.zeros(8, device="npu", dtype=torch.bool)

out = engram_gate_fwd(
    hidden,
    kv,
    weight,
    None,
    1e-6,
    1e-6,
    save_for_backward=False,
    image_token_mask=image_mask,
)[0]
```
