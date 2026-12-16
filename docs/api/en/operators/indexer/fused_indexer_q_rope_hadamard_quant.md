# fused_indexer_q_rope_hadamard_quant

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Supported | Unverified |
| `torch_native` | Supported | Unverified |

## Signature

The default `impl="auto"` is registered to the same entry point as `"triton"`. Omitting `impl` or passing `"auto"` selects Triton without runtime backend fallback.

```python
from sgl_kernel_npu.operators.indexer import fused_indexer_q_rope_hadamard_quant

def fused_indexer_q_rope_hadamard_quant(
    q,
    positions=None,
    cos_sin_cache=None,
    hadamard=None,
    *,
    is_neox_style=True,
    do_quant=True,
    dst_dtype=torch.int8,
    scale_dtype=torch.float16,
    hadamard_is_prepared=False,
    impl="auto",
):
    ...
```

## Description

Fuses the DSA Lightning Indexer Q-path preprocessing steps into a single operator:

1. **64-dim partial RoPE** on the leading 64 channels of each 128-dim head in FP32 (either NeoX split-half or interleaved even/odd pairs), leaving the trailing 64 channels unchanged and rounding rotary outputs to BF16.
2. **Optional 128-point Hadamard transform** in BF16 (`q_rot @ H`) when `do_quant=True` and `hadamard` is provided.
3. **Optional per-row symmetric INT8 dynamic quantization** (with non-zero scales clamped to the normal finite range $[s_{\min}, s_{\max}] = [\operatorname{finfo}(\text{scale\_dtype}).\text{tiny},\, \operatorname{finfo}(\text{scale\_dtype}).\text{max}]$ before quantizing so small non-zero BF16 rows cannot underflow FP16 scales to `0`):

$$
s_{b,h} = \begin{cases}
\operatorname{clamp}\!\left(\dfrac{\max_j |Y_{b,h,j}|}{127},\, s_{\min},\, s_{\max}\right), & \max_j |Y_{b,h,j}| > 0 \\
1, & \text{otherwise}
\end{cases},
\qquad
Q_{b,h,j} = \operatorname{clamp}\!\left(\operatorname{round\_half\_away\_from\_zero}\!\left(\frac{Y_{b,h,j}}{s_{b,h}}\right), -127, 127\right)
$$

When `do_quant=False`, returns `(Y_bf16, None)`. Inputs are not modified.

## Parameters and return value

| Parameter | Type | Shape | Dtype | Default | Description and constraints |
| --- | --- | --- | --- | --- | --- |
| `q` | `torch.Tensor` | `[bs, n_heads, 128]` | `torch.bfloat16` | Required | Query activation before RoPE. |
| `positions` | `torch.Tensor` or `None` | `[bs]` or — | `torch.int32`, `torch.int64` | `None` | Token position indices. Must be provided together with `cos_sin_cache`, or both set to `None` to skip RoPE. |
| `cos_sin_cache` | `torch.Tensor` or `None` | `[max_pos, >=64]` or — | Floating point | `None` | First 32 columns store cosine values and columns `32:64` store sine values. |
| `hadamard` | `torch.Tensor` or `None` | `[128, 128]` or — | Floating point | `None` | Optional Hadamard matrix (cast to BF16). Ignored when `do_quant=False` or `None`. |
| `is_neox_style` | `bool` | — | — | `True` | `True` for NeoX `[0:32, 32:64]` pairs; `False` for interleaved `[0::2, 1::2]` pairs. |
| `do_quant` | `bool` | — | — | `True` | Enables optional Hadamard transform and symmetric INT8 quantization. |
| `dst_dtype` | `torch.dtype` | — | — | `torch.int8` | Quantized output dtype; only `torch.int8` is supported when `do_quant=True`. |
| `scale_dtype` | `torch.dtype` | — | — | `torch.float16` | Quantization scale dtype (`torch.float16` or `torch.float32`). |
| `hadamard_is_prepared` | `bool` | — | — | `False` | Set `True` when `hadamard` rows are already permuted to `[even_rope(32), odd_rope(32), nope(64)]` for interleaved RoPE. |
| `impl` | `str` | — | — | `"auto"` | Keyword-only; `"auto"`, `"triton"`, or `"torch_native"`. |

| Return value | Type | Shape | Dtype | Description and constraints |
| --- | --- | --- | --- | --- |
| `q_out` | `torch.Tensor` | `[bs, n_heads, 128]` | `torch.int8` (`do_quant=True`) or `torch.bfloat16` | Newly allocated contiguous query output on the same device as `q`. |
| `q_scale` | `torch.Tensor` or `None` | `[bs, n_heads]` or — | `scale_dtype` | Per-head quantization scales, or `None` when `do_quant=False`. |

## triton backend

- Uses a `16x128` token-grouped tile kernel (`_q_full_tok16_kernel`) when `n_heads % 16 == 0` on NeoX / Skip-RoPE / non-Hadamard paths so each program broadcasts one token's cosine/sine across 16 heads.
- Selects the masked 16-row kernel (`_q_full_generic_kernel`) when `n_heads` is not divisible by 16 or on interleaved-RoPE Hadamard quantization (avoiding an unmasked stride-2 load + `tl.dot` lowering limitation in Triton-Ascend 3.2). Non-unit innermost strides are made contiguous before launch.

## torch_native backend

- Independent PyTorch implementation performing FP32 partial RoPE, BF16 rounding, BF16 matrix multiplication for Hadamard, and FP32 symmetric INT8 quantization.
- Floating-point reduction order in BF16 matrix multiplication can produce `+-1` LSB differences near INT8 rounding boundaries compared with segmented 2-D `tl.dot`.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.indexer import fused_indexer_q_rope_hadamard_quant

bs, n_heads = 4, 32
q = torch.randn(bs, n_heads, 128, device="npu", dtype=torch.bfloat16)
positions = torch.arange(bs, device="npu", dtype=torch.int64)
cos_sin = torch.randn(64, 64, device="npu", dtype=torch.bfloat16)
hadamard = torch.eye(128, device="npu", dtype=torch.bfloat16)

q_int8, q_scale = fused_indexer_q_rope_hadamard_quant(
    q,
    positions,
    cos_sin,
    hadamard,
    is_neox_style=False,
    impl="auto",
)
print(q_int8.shape, q_int8.dtype, q_scale.shape, q_scale.dtype)
```
