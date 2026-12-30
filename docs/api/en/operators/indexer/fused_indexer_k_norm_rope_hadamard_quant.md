# fused_indexer_k_norm_rope_hadamard_quant

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Supported | Unverified |
| `torch_native` | Supported | Unverified |

## Signature

The default `impl="auto"` is registered to the same entry point as `"triton"`. Omitting `impl` or passing `"auto"` selects Triton without runtime backend fallback.

```python
from sgl_kernel_npu.operators.indexer import fused_indexer_k_norm_rope_hadamard_quant

def fused_indexer_k_norm_rope_hadamard_quant(
    k_proj,
    norm_weight,
    norm_bias=None,
    eps=1e-6,
    positions=None,
    cos_sin_cache=None,
    hadamard=None,
    *,
    is_rms_norm=True,
    is_neox_style=True,
    do_quant=True,
    dst_dtype=torch.int8,
    scale_dtype=torch.float32,
    hadamard_is_prepared=False,
    impl="auto",
):
    ...
```

## Description

Fuses the DSA Lightning Indexer K-path preprocessing steps into a single operator producing contiguous `[bs, 1, 128]` output ready for KV-pool scatter:

1. **Normalization in FP32** across the 128 channels: either RMSNorm (`is_rms_norm=True`) or LayerNorm (`is_rms_norm=False`, with optional `norm_bias`), rounded to BF16.
2. **Optional 64-dim partial RoPE** on the leading 64 channels in FP32 (NeoX split-half or interleaved even/odd layout), leaving the trailing 64 channels unchanged and rounding back to BF16.
3. **Optional 128-point Hadamard transform** in BF16 (`k_rot @ H`) when `do_quant=True` and `hadamard` is provided, followed by **per-row symmetric INT8 dynamic quantization** (with non-zero scales clamped to $[s_{\min}, s_{\max}] = [\operatorname{finfo}(\text{scale\_dtype}).\text{tiny},\, \operatorname{finfo}(\text{scale\_dtype}).\text{max}]$ before quantizing):

$$
s_b = \begin{cases}
\operatorname{clamp}\!\left(\dfrac{\max_j |Y_{b,j}|}{127},\, s_{\min},\, s_{\max}\right), & \max_j |Y_{b,j}| > 0 \\
1, & \text{otherwise}
\end{cases},
\qquad
Q_{b,j} = \operatorname{clamp}\!\left(\operatorname{round\_half\_away\_from\_zero}\!\left(\frac{Y_{b,j}}{s_b}\right), -127, 127\right)
$$

When `do_quant=False`, returns `(k_bf16, None)`. Inputs are not modified.

## Parameters and return value

| Parameter | Type | Shape | Dtype | Default | Description and constraints |
| --- | --- | --- | --- | --- | --- |
| `k_proj` | `torch.Tensor` | `[bs, 128]` or `[bs, 1, 128]` | `torch.bfloat16` | Required | Projected single-head key activations. |
| `norm_weight` | `torch.Tensor` | `[128]` | Floating point | Required | Per-channel multiplicative normalization weight. |
| `norm_bias` | `torch.Tensor` or `None` | `[128]` or — | Floating point | `None` | Optional LayerNorm additive bias; ignored when `is_rms_norm=True`. |
| `eps` | `float` | — | — | `1e-6` | Finite positive epsilon added to variance or mean square. |
| `positions` | `torch.Tensor` or `None` | `[bs]` or — | `torch.int32`, `torch.int64` | `None` | Token position indices. Must match `cos_sin_cache` presence. |
| `cos_sin_cache` | `torch.Tensor` or `None` | `[max_pos, >=64]` or — | Floating point | `None` | First 32 columns store cosine values and columns `32:64` store sine values. |
| `hadamard` | `torch.Tensor` or `None` | `[128, 128]` or — | Floating point | `None` | Optional Hadamard matrix (cast to BF16). Ignored when `do_quant=False` or `None`. |
| `is_rms_norm` | `bool` | — | — | `True` | `True` for RMSNorm; `False` for LayerNorm. |
| `is_neox_style` | `bool` | — | — | `True` | `True` for NeoX `[0:32, 32:64]` pairs; `False` for interleaved `[0::2, 1::2]` pairs. |
| `do_quant` | `bool` | — | — | `True` | Enables optional Hadamard transform and symmetric INT8 quantization. |
| `dst_dtype` | `torch.dtype` | — | — | `torch.int8` | Quantized output dtype; only `torch.int8` is supported when `do_quant=True`. |
| `scale_dtype` | `torch.dtype` | — | — | `torch.float32` | Quantization scale dtype (`torch.float16` or `torch.float32`). |
| `hadamard_is_prepared` | `bool` | — | — | `False` | Set `True` when `hadamard` rows are already permuted to `[even_rope(32), odd_rope(32), nope(64)]` for interleaved RoPE. |
| `impl` | `str` | — | — | `"auto"` | Keyword-only; `"auto"`, `"triton"`, or `"torch_native"`. |

| Return value | Type | Shape | Dtype | Description and constraints |
| --- | --- | --- | --- | --- |
| `k_out` | `torch.Tensor` | `[bs, 1, 128]` | `torch.int8` (`do_quant=True`) or `torch.bfloat16` | Newly allocated contiguous key tensor on the same device as `k_proj`. |
| `k_scale` | `torch.Tensor` or `None` | `[bs]` or — | `scale_dtype` | Per-token symmetric quantization scales (`clamp(max_j |Y_{b,j}| / 127, s_min, s_max)`, or `1` for all-zero rows), or `None` when `do_quant=False`. |

## triton backend

- Processes 16 tokens per program (`16x128` tile), partitioning each 128-dim row once into `[idx0(32), idx1(32), nope(64)]` to evaluate RMSNorm/LayerNorm statistics in registers without redundant global loads, followed by partial RoPE, segmented 2-D `tl.dot` Hadamard, and INT8 quantization.
- Emits contiguous buffers; downstream KV-pool scatter should be issued separately by the caller.

## torch_native backend

- Independent PyTorch implementation executing FP32 RMSNorm/LayerNorm, BF16 rounding, FP32 partial RoPE, BF16 Hadamard matmul, and FP32 symmetric INT8 quantization.
- Floating-point reduction order in BF16 matrix multiplication can produce `+-1` LSB differences near INT8 rounding boundaries compared with segmented 2-D `tl.dot`.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.indexer import fused_indexer_k_norm_rope_hadamard_quant

bs = 8
k_proj = torch.randn(bs, 128, device="npu", dtype=torch.bfloat16)
norm_w = torch.ones(128, device="npu", dtype=torch.float32)
norm_b = torch.zeros(128, device="npu", dtype=torch.float32)
positions = torch.arange(bs, device="npu", dtype=torch.int64)
cos_sin = torch.randn(64, 64, device="npu", dtype=torch.bfloat16)
hadamard = torch.eye(128, device="npu", dtype=torch.bfloat16)

k_int8, k_scale = fused_indexer_k_norm_rope_hadamard_quant(
    k_proj,
    norm_w,
    norm_b,
    1e-6,
    positions,
    cos_sin,
    hadamard,
    is_rms_norm=False,
    is_neox_style=False,
    impl="auto",
)
print(k_int8.shape, k_int8.dtype, k_scale.shape, k_scale.dtype)
```
