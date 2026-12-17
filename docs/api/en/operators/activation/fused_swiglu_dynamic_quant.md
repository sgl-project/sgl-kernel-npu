# fused_swiglu_dynamic_quant

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `ascendc` | Supported | Unsupported |
| `torch_native` | Supported | Unverified |

## Signature

`auto` is registered to the same entry point as `ascendc` on `arch22` (`Ascend910B` and `Ascend910_93`). Omitting `impl` or passing `"auto"` selects `ascendc` without automatic fallback.

```python
from sgl_kernel_npu.operators.activation import fused_swiglu_dynamic_quant

def fused_swiglu_dynamic_quant(x, *, impl="auto"):
    ...
```

## Description

Applies split-half SwiGLU activation to dense or shared-expert MLP `gate_up` projections `[..., 2 * C]` and dynamically quantizes each output row of width $C$ to symmetric INT8 for downstream W8A8 `down_proj`.

Splitting the last axis of each flattened row $t$ into $G_t = X_{t, 0:C}$ and $U_t = X_{t, C:2C}$:

$$
Y_{t,j} = \big(G_{t,j} \cdot \sigma(G_{t,j})\big) \cdot U_{t,j}, \qquad j \in \{0, \dots, C-1\}
$$

$$
s_t = \begin{cases}
\max_j |Y_{t,j}| / 127, & \max_j |Y_{t,j}| > 10^{-12}, \\
10^{-12}, & \max_j |Y_{t,j}| \le 10^{-12},
\end{cases}
\qquad
Q_{t,j} = \operatorname{clamp}_{[-127, 127]}\!\left(\operatorname{rint}\!\left(\operatorname{cast}_{\mathrm{fp16}}\!\left(\frac{Y_{t,j}}{s_t}\right)\right)\right)
$$

where $Q_{t,j} = 0$ when $\max_j |Y_{t,j}| \le 10^{-12}$.

## Parameters and return value

| Parameter | Type | Shape | Dtype | Default | Description and constraints |
| --- | --- | --- | --- | --- | --- |
| `x` | `torch.Tensor` | `[..., 2 * C]` | `torch.bfloat16`, `torch.float16` | Required | Contiguous NPU tensor with at least 2 dimensions. The first `C` columns hold `gate` and the second `C` columns hold `up`; `C` must be a multiple of `128` in `[128, 18432]`. |
| `impl` | `str` | — | — | `"auto"` | Keyword-only; accepts `"auto"`, `"ascendc"`, or `"torch_native"`. |

| Return value | Type | Shape | Dtype | Description and constraints |
| --- | --- | --- | --- | --- |
| `y_q` | `torch.Tensor` | `[..., C]` | `torch.int8` | Contiguous quantized SwiGLU activation on `x`'s device. |
| `y_scale` | `torch.Tensor` | `[...]` | `torch.float32` | Contiguous per-token dequantization scale on `x`'s device. |

Inputs must not require gradients and are never modified in place.

## ascendc backend

- Registered on `arch22` (`SUPPORTED_ARCHS 2201`, covering `Ascend910B` and `Ascend910_93`) and distributes flattened rows dynamically across active AIV cores.
- Selects an adaptive UB tile size from device UB capacity while keeping the full FP32 activated row `[C]` UB-resident, emitting each quantized INT8 row in a single full-row vector quantization pass and a single continuous DMA store.

## torch_native backend

- Independent PyTorch reference implementation evaluating `F.silu(gate) * up` in FP32 and per-row symmetric INT8 quantization without calling the Ascend C kernel.
- Transcendental `silu` differences may cause at most $\pm 1$ INT8 LSB differences near half-integer quantization boundaries.

## Example

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.activation import fused_swiglu_dynamic_quant

x = torch.randn(32, 2048, device="npu", dtype=torch.bfloat16)
y_q, y_scale = fused_swiglu_dynamic_quant(x)
y_q_ref, y_scale_ref = fused_swiglu_dynamic_quant(x, impl="torch_native")

torch.testing.assert_close(y_scale, y_scale_ref, rtol=5e-3, atol=1e-6)
assert (y_q.int() - y_q_ref.int()).abs().max().item() <= 1
```
