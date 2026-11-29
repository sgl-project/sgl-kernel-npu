# fused_gdn_rmsnorm_gated_quant

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `ascendc` | Supported | Unsupported |
| `torch_native` | Supported | Unverified |

## Signature

`auto` is registered to the same entry point as `ascendc` on `arch22` (`Ascend910B` and `Ascend910_93`). Omitting `impl` or passing `"auto"` selects `ascendc` without automatic fallback.

```python
from sgl_kernel_npu.operators.norm import fused_gdn_rmsnorm_gated_quant

def fused_gdn_rmsnorm_gated_quant(
    x,
    z,
    weight,
    eps=1e-6,
    activation="swish",
    in_scale=1.0,
    *,
    impl="auto",
):
    ...
```

## Description

Applies per-head RMS normalization (`D = 128`) and elementwise gating (`swish`/`silu` or `sigmoid`) to 3D Gated DeltaNet (GDN) attention outputs, then dynamically quantizes each flattened token row `[num_heads * 128]` to symmetric INT8 for downstream W8A8 output projection (`out_proj`).

For token row $t$, head $h \in \{0, \dots, H-1\}$, and channel $d \in \{0, \dots, 127\}$ with $\tilde{X}_{t,h,d} = s_{\mathrm{in}} X_{t,h,d}$:

$$
r_{t,h} = \frac{1}{\sqrt{\frac{1}{128}\sum_{d=0}^{127} \tilde{X}_{t,h,d}^{2} + \varepsilon}}
$$

$$
Y_{t,h,d} = \tilde{X}_{t,h,d} \cdot r_{t,h} \cdot w_d \cdot g(Z_{t,h,d}), \quad
g(z) = \begin{cases}
\sigma(z), & \text{if } \text{activation} = \text{"sigmoid"}, \\
z \cdot \sigma(z), & \text{if } \text{activation} \in \{\text{"swish"}, \text{"silu"}\}.
\end{cases}
$$

With flattened row $Y_t \in \mathbb{R}^{128H}$ and $m_t = \max_j |Y_{t,j}|$, per-row dynamic symmetric INT8 quantization computes:

$$
s_t = \begin{cases}
m_t / 127, & m_t > 10^{-12}, \\
10^{-12}, & m_t \le 10^{-12},
\end{cases}
\qquad
Q_{t,j} = \operatorname{clamp}_{[-127, 127]}\!\left(\operatorname{rint}\!\left(\operatorname{cast}_{\mathrm{fp16}}\!\left(\frac{Y_{t,j}}{s_t}\right)\right)\right)
$$

where $Q_{t,j} = 0$ when $m_t \le 10^{-12}$.

## Parameters and return value

| Parameter | Type | Shape | Dtype | Default | Description and constraints |
| --- | --- | --- | --- | --- | --- |
| `x` | `torch.Tensor` | `[rows, num_heads, 128]` | `torch.bfloat16`, `torch.float16` | Required | Per-head input activation on an NPU; `num_heads` must be an even integer in `[2, 48]`. `ascendc` requires `stride(1) == 128`, `stride(2) == 1`, and when `rows > 1`, `stride(0) >= num_heads * 128` divisible by 16. |
| `z` | `torch.Tensor` | `[rows, num_heads, 128]` | `torch.bfloat16`, `torch.float16` | Required | Gate logits on `x`'s device with matching shape. Supports row-strided slices under the same stride alignment rules as `x`. |
| `weight` | `torch.Tensor` | `[128]` | `torch.bfloat16`, `torch.float16`, `torch.float32` | Required | Contiguous 1D per-head RMSNorm scale vector on `x`'s device. |
| `eps` | `float` | — | — | `1e-6` | Non-negative finite stability constant added to the per-head mean square. |
| `activation` | `str` | — | — | `"swish"` | Gate activation; accepts `"swish"`, `"silu"`, or `"sigmoid"`. |
| `in_scale` | `float` | — | — | `1.0` | Finite scalar multiplier applied to `x` in FP32 prior to RMS normalization. |
| `impl` | `str` | — | — | `"auto"` | Keyword-only; accepts `"auto"`, `"ascendc"`, or `"torch_native"`. |

| Return value | Type | Shape | Dtype | Description and constraints |
| --- | --- | --- | --- | --- |
| `y_q` | `torch.Tensor` | `[rows, num_heads * 128]` | `torch.int8` | Contiguous quantized output on `x`'s device. |
| `y_scale` | `torch.Tensor` | `[rows]` | `torch.float32` | Contiguous per-row dequantization scale on `x`'s device. |

Inputs must not require gradients and are never modified in place.

## ascendc backend

- Registered on `arch22` (`SUPPORTED_ARCHS 2201`, covering `Ascend910B` and `Ascend910_93`) and partitions rows dynamically across active AIV cores.
- Computes all head inverse-RMS factors in parallel on vector units and broadcasts them per head without per-head scalar synchronization, reading row-strided `x` and `z` views directly without intermediate copies.

## torch_native backend

- Independent PyTorch reference implementation that evaluates the FP32 gated RMSNorm and per-row dynamic INT8 quantization formula without invoking the Ascend C kernel.
- Differences in transcendental evaluation (`Reciprocal`/`Exp`) and reduction order may cause at most $\pm 1$ INT8 LSB differences near quantization rounding boundaries.

## Example

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.norm import fused_gdn_rmsnorm_gated_quant

x = torch.randn(16, 32, 128, device="npu", dtype=torch.bfloat16)
z = torch.randn(16, 32, 128, device="npu", dtype=torch.bfloat16)
weight = torch.ones(128, device="npu", dtype=torch.float32)

y_q, y_scale = fused_gdn_rmsnorm_gated_quant(x, z, weight, eps=1e-6, activation="swish")
y_q_ref, y_scale_ref = fused_gdn_rmsnorm_gated_quant(
    x, z, weight, eps=1e-6, activation="swish", impl="torch_native"
)
torch.testing.assert_close(y_scale, y_scale_ref, rtol=5e-3, atol=1e-6)
assert (y_q.int() - y_q_ref.int()).abs().max().item() <= 1
```
