# hc_combine

## Hardware support

| impl | arch22 | arch35 |
| --- | --- | --- |
| `tilelang` | Unsupported | Supported |
| `triton` | Supported | Supported |
| `auto` | Supported | Supported |
| `torch_native` | Supported | Supported |

## Signature

`auto` → `tilelang` on `arch35` when `tilelang` is installed and `hs` is a multiple of 64 in `[64, 8192]`, otherwise `triton`.

```python
from sgl_kernel_npu.operators.hyper_conn import hc_combine

def hc_combine(
    block,
    residual,
    normed,
    weight,
    hc,
    hs,
    *,
    norm_weight=None,
    norm_eps=1e-6,
    impl="auto",
):
    ...
```

## Description

Add the same block row to `hc` residual groups of width `hs`, each with its own gate, for arbitrary positive integers `(hc, hs)`:

```text
gate = 2 * sigmoid(normed @ weight.T / hc)  # [R, hc]
output[r, h*hs+d] = residual[r, h*hs+d] + gate[r, h] * block[r, d]
```

Here `h=0..hc-1` and `d=0..hs-1`. The output is contiguous BF16 `[R, hc*hs]`. When optional `norm_weight` (`BF16 [hc*hs]`) is provided, the kernel also fuses the next-layer `hc × hs` Grouped Gemma RMSNorm on the BF16 combined residual and returns `(output, output_normed)`.

All tensors are on the same NPU. Inputs are not modified; zero rows return empty output.

## Parameters and return value

| Parameter | Type | Shape / dtype | Default | Constraints |
| --- | --- | --- | --- | --- |
| `block` | Tensor | [R, hs], BF16 | required | Contiguous NPU input. |
| `residual / normed` | Tensor | [R, hc*hs], BF16 | required | Contiguous on `block.device`. |
| `weight` | Tensor | [hc, hc*hs], BF16 | required | Contiguous on `block.device`. |
| `hc / hs` | int | — | required | Positive integers (`hc >= 1`, `hs >= 1`). |
| `norm_weight` | Tensor \| None | [hc*hs], BF16 | None | Optional keyword-only contiguous weight on `block.device` to fuse next-layer Grouped Gemma RMSNorm. |
| `norm_eps` | float | — | 1e-6 | Keyword-only finite positive epsilon used when `norm_weight` is provided. |
| `impl` | str | — | "auto" | Keyword-only: `auto`, `tilelang`, `triton`, `torch_native`. |

| Return | Type | Shape | Dtype | Device / layout |
| --- | --- | --- | --- | --- |
| `output` | Tensor \| tuple[Tensor, Tensor] | `[R, hc*hs]` (or pair) | BF16 | Input device; contiguous, newly allocated. Returns `(output, output_normed)` when `norm_weight` is provided. |

## tilelang

Available on `arch35` when TileLang-Ascend (CANN 9.2+) is installed and `hs` is a multiple of 64 in `[64, 8192]`. Fuses FP32 gate dot-product, gated residual combine, and optional next-layer Grouped Gemma RMSNorm into a single AIV SimdVF kernel. Explicit `impl="tilelang"` raises `ValueError` on unsupported shapes.

## triton

Checks input metadata before launch. Supports arbitrary positive `(hc, hs)`, graph capture, and replay after in-place input updates.

## torch_native

Independent CPU FP64 reference; returns results to the input device. Use outside graph capture. Select explicitly with `impl="torch_native"`.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.hyper_conn import hc_combine

residual = torch.randn(1, 8192, device="npu", dtype=torch.bfloat16)
block = torch.randn(1, 2048, device="npu", dtype=residual.dtype)
weight = torch.zeros(4, 8192, device="npu", dtype=residual.dtype)
y = hc_combine(block, residual, residual, weight, 4, 2048, impl="auto")
```
