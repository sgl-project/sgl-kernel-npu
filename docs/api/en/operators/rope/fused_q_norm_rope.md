# fused_q_norm_rope

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Supported | Supported |
| `torch_native` | Supported | Supported |

## Signature

`auto` is registered to the same entry point as `triton`. All tensors must share
one device; the `triton` backend requires NPU tensors, while `torch_native`
also accepts CPU tensors.

```python
from sgl_kernel_npu.operators.rope import fused_q_norm_rope

def fused_q_norm_rope(
    q_input,
    q_output,
    eps,
    freqs_cis,
    positions,
    *,
    impl="auto",
): ...
```

## Description

Fuses weightless per-head RMSNorm and interleaved partial RoPE on the last `rope_dim` channels of the query, matching the CUDA `fused_q_norm_rope` kernel used by the ERNIE 5.5 Flash HCA / DSpark attention q path. With batch size `B`, head count `H`, head dimension `D`, rope width `R`, `N = D - R`, and position `p = positions[b]`:

```text
x      = q_input[b, h].float()                        # [D]
factor = rsqrt(mean(x * x) + eps)                     # FP32; skipped when eps is None
x      = round_to_input_dtype(x * factor).float()     # skipped when eps is None
y[:N]  = x[:N]                                        # unrotated; normalized if eps is given
for j in range(R // 2):
    x0, x1 = x[N + 2j], x[N + 2j + 1]
    c, s   = freqs_real[p, 2j], freqs_real[p, 2j + 1]
    y[N + 2j]     = x0 * c - x1 * s
    y[N + 2j + 1] = x0 * s + x1 * c
q_output[b, h] = cast(y, q_input.dtype)
```

The epsilon is **inside** the square root and the mean divides by `head_dim` over all `D` elements. The normalized values are rounded to `q_input.dtype` (BF16/FP16) before RoPE, as in the CUDA kernel. `eps=None` skips RMSNorm entirely and only copies the non-rope channels and rotates the tail.

`freqs_cis` is either a `complex64` table `[max_pos, R/2]` (real = cosine, imaginary = sine) or a contiguous FP32 interleaved table `[max_pos, R]` storing cosine at even index `2j` and sine at odd index `2j+1` (equivalent to `torch.view_as_real(freqs_cis).flatten(-2)`). `positions[b]` selects row `p` of the table. Device values of `positions` are not read on the host; callers must keep them within `[0, max_pos)`. Adjacent pairs are rotated (GPT-J interleaved layout).

`q_input` may be a strided view whose batch stride is larger than `H * D`, for example `qg[:, :q_up].unflatten(1, (H, D))` from the merged `[q_up | gate]` `wq_b` projection. The op writes the full result into the preallocated contiguous `q_output` and returns it, without modifying `q_input`, `freqs_cis`, or `positions`.

Early exit: after argument validation, when `B == 0` or `H == 0` the operator launches no kernel and returns `q_output` unchanged.

## Parameters and return value

Arguments are validated on the host from metadata only before implementation dispatch; invalid types, shapes, strides, dtypes, values or devices raise `TypeError` or `ValueError`.

| Parameter | Type | Shape | Dtype | Default | Description and constraints |
| --- | --- | --- | --- | --- | --- |
| `q_input` | `torch.Tensor` | `[B, H, D]` | `torch.bfloat16`, `torch.float16` | Required | Input Q on the NPU device (CPU accepted by `torch_native`); `B >= 0`, `H >= 0`, `2 <= D <= 2048`. Must have unit last stride and head stride equal to `D`; the batch stride is arbitrary (may exceed `H * D`). Not modified. |
| `q_output` | `torch.Tensor` | `[B, H, D]` | Same as `q_input` | Required | Contiguous output buffer with the same shape, dtype and device as `q_input`. Fully overwritten in place when `B > 0` and `H > 0`; returned unchanged when `B == 0` or `H == 0`. |
| `eps` | `float` or `None` | — | — | Required | Finite positive Python real added inside `rsqrt`, or `None` to skip RMSNorm. `0`, negative values, NaN, Inf, `bool` and non-numeric values are rejected (`ValueError`/`TypeError`). |
| `freqs_cis` | `torch.Tensor` | `[max_pos, R // 2]` (complex64) or `[max_pos, R]` (FP32) | `torch.complex64` or `torch.float32` | Required | Contiguous 2D table on the same device as `q_input`; `max_pos >= 1`. complex64 stores cos/sin in real/imag; float32 stores interleaved cos/sin at even/odd indices. `R` must be even and satisfy `2 <= R <= D`. Not modified. |
| `positions` | `torch.Tensor` | `[B]` | `torch.int32` or `torch.int64` | Required | 1D tensor on the same device as `q_input` with length `B`; arbitrary stride is supported. Values are not read on the host and must stay within `[0, max_pos)`. Not modified. |
| `impl` | `str` | — | — | `"auto"` | Keyword-only; accepts `"auto"`, `"triton"`, or `"torch_native"`. `auto` selects the Triton implementation. |

The rope width is derived from `freqs_cis`: `R = 2 * shape[1]` for complex64 and `R = shape[1]` for FP32. `D` must satisfy `2 <= D <= 2048`; `R` must be even and satisfy `2 <= R <= D`. Invalid metadata raises `TypeError` or `ValueError` without synchronizing device data. The upper bound on `D` bounds the nope and rope-tail blocks so live FP32 vectors stay within the unified-buffer budget.

| Return value | Type | Shape | Dtype | Description and constraints |
| --- | --- | --- | --- | --- |
| `q_output` | `torch.Tensor` | `[B, H, D]` | Same as `q_input` | The exact same tensor object passed in, on the same device, containing the fused result. Returned unchanged, without a kernel launch, when `B == 0` or `H == 0`. |

Side effects: `q_output` is written in place and returned; `q_input`, `freqs_cis`, and `positions` are not modified. `q_output` must not alias `q_input` or `freqs_cis`.

## triton backend

One program per batch row and a loop over all heads: `positions[b]` and the
`freqs_cis` row are loaded once and reused across the heads of that batch. The
non-rope slice and the rope tail are loaded once each as contiguous masked
blocks (no stride-2 gather/scatter), their squares are summed once for the
RMSNorm factor, normalized values are rounded to the input dtype, and the tail
is deinterleaved/reinterleaved in-register (`reshape`/`split`/`join`) for the
FP32 rotation before the dtype cast on store. `head_dim`, `rope_dim` and the
head count are compile-time constants, while the `q_input` batch stride and
`positions` stride are runtime arguments, so no host synchronization or input
copy is needed. Callers must pass NPU tensors.

## torch_native backend

Independent, fully tensorized PyTorch reference used for accuracy comparison; it does not call Triton. It supports both `freqs_cis` dtypes and runs on CPU or NPU valid inputs.

## Example

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.rope import fused_q_norm_rope

T, H, D, R = 17, 8, 512, 64
q_up = H * D
gate_dim = 256
# q is a strided view of the merged [q_up | gate] projection output.
qg = torch.randn(T, q_up + gate_dim, dtype=torch.bfloat16, device="npu")
q = qg[:, :q_up].unflatten(1, (H, D))

angles = torch.randn(256, R // 2, dtype=torch.float32)
freqs_cis = torch.complex(angles.cos(), angles.sin()).to("npu")
positions = torch.randint(0, 256, (T,), dtype=torch.int64, device="npu")

q_out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
result = fused_q_norm_rope(q, q_out, 1e-6, freqs_cis, positions)
assert result is q_out
q_ref = torch.empty_like(q_out)
fused_q_norm_rope(q, q_ref, 1e-6, freqs_cis, positions, impl="torch_native")
torch.testing.assert_close(q_out, q_ref, rtol=1e-2, atol=1e-2)
```
