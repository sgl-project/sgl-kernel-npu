# qsa_rmsnorm_mrope

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | BF16 | BF16, FP8 E4M3 |
| `torch_native` | BF16 | BF16, FP8 E4M3 |

## Signature

```python
from sgl_kernel_npu.operators.norm import qsa_rmsnorm_mrope

qsa_rmsnorm_mrope(
    tensor, weight, cos_sin, eps, mrope_section, rope_dim, positions=None,
    *, output_dtype=None, cache=None, cache_slots=None, impl="auto",
)
```

The default, `auto`, selects `triton`. The table lists output types. Inputs and weights remain BF16.

Before gathering RoPE rows, call `can_use_qsa_rmsnorm_mrope(input_dtype, weight_dtype, rope_dim, head_dim=tensor.shape[-1])` to check whether Triton supports the dtypes and widths. The check assumes a head width of 128 if you omit `head_dim`.

## Description

For each token and head compute y = x * rsqrt(mean(x²) + eps) * (1 + weight) across D features in FP32, then round to BF16. Rotate the first R features as split-half pairs (a, b) → (a cos − b sin, b cos + a sin), rounding each product to BF16. The remaining features keep their normalized values.

## Parameters and return values

All tensors are on the same NPU.

| Parameter | Type and shape | Meaning and constraints |
| --- | --- | --- |
| `tensor` | BF16 [T, H, D] | Input features with last stride 1. Triton supports head widths D up to 128. |
| `weight` | BF16 [D] | Contiguous Gemma scale offset. |
| `cos_sin` | BF16/FP32 tensor | Cosines followed by sines, last stride 1. Pass text rows [T, R], gathered axis rows [3, T, R], or a lookup table [P, R] with positions. |
| `eps` | float | Added to the mean square before taking its inverse square root. |
| `mrope_section` | list[int] | Three section widths for interleaved axes. Ignored for text rows. |
| `rope_dim` | int | R, a power of two between 2 and D inclusive. |
| `positions` | int32/int64 [3, T] or None | Default None uses pregathered rows. For lookup supply three axes with indices in [-P, P). |
| `output_dtype` | `None` or `torch.float8_e4m3fn` | `None` keeps BF16. On arch35, E4M3 output uses unit scale and saturates finite overflow at ±448. |
| `cache` | E4M3 [S,1,D] | Writable contiguous key cache with S > 0 and H = 1. Requires cache_slots and FP8 output. |
| `cache_slots` | int32/int64 [T] | Contiguous IDs. Slots outside [0,S) are skipped. Slot zero is valid. Only dummy slots may repeat. |
| `impl` | str | Keyword-only, one of `"auto"`, `"triton"`, `"torch_native"`. |

| Return value | Meaning |
| --- | --- |
| BF16 / FP8 E4M3 [T, H, D] | Normalized features with the rotary prefix replaced. |
| FP8 E4M3 [S, 1, D] | With cache, returns the same cache after in-place updates. |

## triton backend

Normalizes and rotates together. When looking up positions, table values are rounded to BF16 first. For FP8 output, Triton preserves the BF16 rounding of the normalized and rotated features and converts them to E4M3 at the final store.

## torch_native backend

Uses independent PyTorch reductions and split-half rotation. For FP8 output it clamps the BF16 result to [-448, 448] before casting.

## Example

```python
import torch
from sgl_kernel_npu.operators.norm import qsa_rmsnorm_mrope

x = torch.randn(2, 4, 128, dtype=torch.bfloat16, device="npu")
w = x.new_zeros(128)
angles = torch.randn(8, 32, device=x.device)
cache = torch.cat((angles.cos(), angles.sin()), dim=1)
pos = torch.tensor([[0, 1], [2, 3], [4, 5]], device=x.device)
y = qsa_rmsnorm_mrope(x, w, cache, 1e-6, [11, 11, 10], 64, pos)
assert y.shape == x.shape

# Optional on arch35
y_fp8 = qsa_rmsnorm_mrope(
    x, w, cache, 1e-6, [11, 11, 10], 64, pos, output_dtype=torch.float8_e4m3fn
)
```
