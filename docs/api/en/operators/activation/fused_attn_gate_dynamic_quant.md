# fused_attn_gate_dynamic_quant

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `ascendc` | Supported | Unsupported |
| `torch_native` | Supported | Unverified |

## Signature

`auto` is registered to the same entry point as `ascendc` on `arch22` (`Ascend910B` and `Ascend910_93`). Omitting `impl` or passing `"auto"` selects `ascendc` without automatic fallback.

```python
from sgl_kernel_npu.operators.activation import fused_attn_gate_dynamic_quant

def fused_attn_gate_dynamic_quant(attn_out, gate, *, impl="auto"):
    ...
```

## Description

Fuses elementwise sigmoid gating of attention outputs with per-row symmetric dynamic INT8 quantization:

$$
Y_t = \operatorname{flatten}(A_t) \odot \sigma\!\big(\operatorname{flatten}(G_t)\big) \in \mathbb{R}^{W}
$$

$$
s_t = \begin{cases}
\max_j |Y_{t,j}| / 127, & \max_j |Y_{t,j}| > 10^{-12}, \\
10^{-12}, & \max_j |Y_{t,j}| \le 10^{-12},
\end{cases}
\qquad
Q_{t,j} = \operatorname{clamp}_{[-127, 127]}\!\left(\operatorname{rint}\!\left(\operatorname{cast}_{\mathrm{fp16}}\!\left(\frac{Y_{t,j}}{s_t}\right)\right)\right)
$$

where $Q_{t,j} = 0$ when $\max_j |Y_{t,j}| \le 10^{-12}$. Both 2D views `[rows, width]` and zero-copy strided 3D slices `[rows, num_heads, head_dim]` (for example, per-head interleaved query-gate projections) are accepted directly without materializing a contiguous `.reshape()` copy before W8A8 `o_proj`.

## Parameters and return value

| Parameter | Type | Shape | Dtype | Default | Description and constraints |
| --- | --- | --- | --- | --- | --- |
| `attn_out` | `torch.Tensor` | `[rows, width]` or `[rows, num_heads, head_dim]` | `torch.bfloat16`, `torch.float16` | Required | Contiguous attention output on an NPU. Flattened row width `width` must be a multiple of 32 in `[32, 8192]`. |
| `gate` | `torch.Tensor` | `[rows, width]` or `[rows, num_heads, head_dim]` | `torch.bfloat16`, `torch.float16` | Required | Gate logits on `attn_out`'s device with matching flattened width. On `ascendc`, 2D `gate` requires `stride(1) == 1` and 16-element-aligned `stride(0) >= width` (when `rows > 1`); 3D `gate` requires `head_dim % 16 == 0`, `stride(2) == 1`, 16-element-aligned `stride(1) >= head_dim` within 16-bit DMA block stride, and 16-element-aligned `stride(0)` (when `rows > 1`). |
| `impl` | `str` | — | — | `"auto"` | Keyword-only; accepts `"auto"`, `"ascendc"`, or `"torch_native"`. |

| Return value | Type | Shape | Dtype | Description and constraints |
| --- | --- | --- | --- | --- |
| `y_q` | `torch.Tensor` | `[rows, width]` | `torch.int8` | Contiguous quantized output on `attn_out`'s device. |
| `y_scale` | `torch.Tensor` | `[rows]` | `torch.float32` | Contiguous per-row dequantization scale on `attn_out`'s device. |

Inputs must not require gradients and are never modified in place.

## ascendc backend

- Registered on `arch22` (`SUPPORTED_ARCHS 2201`, covering `Ascend910B` and `Ascend910_93`) and distributes rows dynamically across available AIV cores.
- Uses hardware strided 2D DMA transfers when `gate` is a non-contiguous 3D slice `[rows, num_heads, head_dim]`, eliminating standalone `contiguous()` + `sigmoid` + `mul` + `dynamic_quant` launches.

## torch_native backend

- Independent PyTorch reference implementation computing `attn_out.float() * torch.sigmoid(gate.float())` and per-row symmetric INT8 quantization without calling the Ascend C kernel.
- Transcendental approximation differences in `sigmoid` may produce at most $\pm 1$ INT8 LSB differences near half-integer rounding ties.

## Example

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.activation import fused_attn_gate_dynamic_quant

rows, num_heads, head_dim = 16, 16, 256
attn_out = torch.randn(rows, num_heads, head_dim, device="npu", dtype=torch.bfloat16)
qgate_kv = torch.randn(rows, num_heads * 2 * head_dim + 512, device="npu", dtype=torch.bfloat16)
gate = qgate_kv[:, : num_heads * 2 * head_dim].view(rows, num_heads, 2 * head_dim)[..., head_dim:]

y_q, y_scale = fused_attn_gate_dynamic_quant(attn_out, gate)
y_q_ref, y_scale_ref = fused_attn_gate_dynamic_quant(attn_out, gate, impl="torch_native")
torch.testing.assert_close(y_scale, y_scale_ref, rtol=5e-3, atol=1e-6)
assert (y_q.int() - y_q_ref.int()).abs().max().item() <= 1
```
