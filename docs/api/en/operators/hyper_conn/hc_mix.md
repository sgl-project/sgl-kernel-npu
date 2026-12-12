# hc_mix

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
from sgl_kernel_npu.operators.hyper_conn import hc_mix

def hc_mix(x, down, up, hc, hs, *, impl="auto"):
    ...
```

## Description

General Hyper-Connection sigmoid-gated mixing for positive integers `(hc, hs, L)`. Contiguous BF16 `x[R, hc*hs]`, `down[L, hc*hs]`, `up[hc*hs, L]`. Returns contiguous BF16 `[R, hs]`.

All tensors are on the same NPU. Inputs are not modified; zero rows return empty output.

Let `h = SiLU(x @ down.T / hc)` and `g = sigmoid(h @ up.T)`. Reshape `x` and `g` to `[R, hc, hs]`; output `sum(g * x, dim=1) / hc`. Both fast backends run BF16 GEMMs (`down`/`up` projections and BF16 SiLU activation) with FP32 accumulation, SiLU, and weighted-sum reduction, rounding the final output to BF16.

## Parameters and return value

| Parameter | Type | Shape / dtype | Default | Constraints |
| --- | --- | --- | --- | --- |
| `x` | Tensor | [R, hc*hs], BF16 | required | Contiguous NPU input. |
| `down` | Tensor | [L, hc*hs], BF16 | required | Contiguous on `x.device`, `L >= 1`. |
| `up` | Tensor | [hc*hs, L], BF16 | required | Contiguous on `x.device`. |
| `hc / hs` | int | — | required | Positive integers (`hc >= 1`, `hs >= 1`). |
| `impl` | str | — | "auto" | Keyword-only: `auto`, `tilelang`, `triton`, `torch_native`. |

| Return | Type | Shape | Dtype | Device / layout |
| --- | --- | --- | --- | --- |
| `output` | Tensor | [R, hs] | BF16 | Input device; contiguous, newly allocated. |

## tilelang

Available on `arch35` when TileLang-Ascend (CANN 9.2+) is installed and `hs` is a multiple of 64 in `[64, 8192]`. Small batches (`R <= 32`) with 16-aligned `L <= 512` use fused Cube MixedKernels; larger batches combine `F.linear` with TileLang SimdVF kernels. Explicit `impl="tilelang"` raises `ValueError` on unsupported shapes.

## triton

Checks input metadata before launch. Supports arbitrary positive `(hc, hs, L)`, graph capture, and replay after in-place input updates.

## torch_native

Independent CPU FP64 reference; returns results to the input device. Use outside graph capture. Select explicitly with `impl="torch_native"`.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.hyper_conn import hc_mix

x = torch.randn(1, 8192, device="npu", dtype=torch.bfloat16)
down = torch.zeros(256, 8192, device="npu", dtype=x.dtype)
up = torch.zeros(8192, 256, device="npu", dtype=x.dtype)
y = hc_mix(x, down, up, 4, 2048, impl="auto")
```
