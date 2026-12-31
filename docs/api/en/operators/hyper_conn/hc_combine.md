# hc_combine

## Hardware support

arch22 is split because the two members of that family are validated
differently. A3 means Ascend910_93 series, A2 means Ascend910B series.

| Implementation | arch22 A3 | arch22 A2 | arch35 |
| --- | --- | --- | --- |
| `tilelang` | Unsupported | Unsupported | Supported |
| `triton` | Supported | Unverified | Supported |
| `ascendc` | Supported | Unverified | Unsupported |
| `auto` | Supported | Unverified | Supported |
| `torch_native` | Supported | Unverified | Supported |

`auto` prefers `tilelang` on `arch35` when TileLang-Ascend is installed,
`precomputed_gates is None`, and `hs` is a multiple of 64 in `[64, 8192]`, and
otherwise selects the generalized `triton` path on both `arch22` and `arch35`.
Explicit `impl="ascendc"` uses BF16 `F.linear` projection plus the arch22
CANN/ACLNN AIV operator `hyper_conn_branch_combine` (`SUPPORTED_ARCHS 2201`);
arch35 rejects `impl="ascendc"` via `UnsupportedGenerationError` in the registry.

## Signature

```python
from typing import Optional
import torch
from sgl_kernel_npu.operators.hyper_conn import hc_combine

def hc_combine(
    block: torch.Tensor,
    residual: torch.Tensor,
    normed: torch.Tensor,
    weight: torch.Tensor,
    hc: int,
    hs: int,
    out: Optional[torch.Tensor] = None,
    *,
    norm_weight: Optional[torch.Tensor] = None,
    norm_eps: float = 1e-6,
    precomputed_gates: Optional[torch.Tensor] = None,
    impl: str = "auto",
):
    ...
```

## Description

Project per-branch injection gates from `normed` and add the gated `block`
output onto every branch of `residual` for positive integers `(hc, hs)`:

```text
gate = 2 * sigmoid((normed @ weight.T) / hc)
out[r, c * hs + d] = residual[r, c * hs + d] + gate[r, c] * block[r, d]
```

When optional `norm_weight` (`BF16 [hc * hs]`) is provided, the kernel also
fuses the next-layer `hc × hs` Grouped Gemma RMSNorm on the BF16 combined
residual and returns `(output, output_normed)`. When optional `precomputed_gates`
(`BF16/FP32 [R, hc]`) is provided, the gate projection is skipped.

On A3, the Triton path handles `(R, hc, hs) = (64, 4, 2048)` in a single
kernel when `norm_weight` is present and `precomputed_gates` is absent.
Each program computes one branch's gate in FP32, applies the residual update,
and normalizes the BF16 result. The caller can pass the normalized output to
the next mix if no intervening operation changes the residual or row order.

All tensors are on the same NPU. Inputs are not modified; zero rows return empty
output.

## Parameters and return value

| Parameter | Type | Shape / dtype | Default | Constraints |
| --- | --- | --- | --- | --- |
| `block` | `torch.Tensor` | `[R, hs]`, BF16 | Required | Contiguous NPU input. |
| `residual` | `torch.Tensor` | `[R, hc * hs]`, BF16 | Required | Contiguous on `block.device`. |
| `normed` | `torch.Tensor` | `[R, hc * hs]`, BF16 | Required | Contiguous on `block.device`. |
| `weight` | `torch.Tensor` | `[hc, hc * hs]`, BF16 | Required | Contiguous on `block.device`. |
| `hc` | `int` | — | Required | Positive integer (`ascendc` requires power of two in `[1, 8]`). |
| `hs` | `int` | — | Required | Positive integer (`ascendc` requires multiple of 16 in `[16, 4096]`). |
| `out` | `torch.Tensor` or `None` | `[R, hc * hs]`, BF16 | `None` | Optional contiguous NPU buffer not aliasing or overlapping any input; cannot be combined with `norm_weight`. |
| `norm_weight` | `torch.Tensor` or `None` | `[hc * hs]`, BF16 | `None` | Optional keyword-only contiguous weight on `block.device` to fuse next-layer Grouped Gemma RMSNorm. |
| `norm_eps` | `float` | — | `1e-6` | Keyword-only finite positive epsilon used when `norm_weight` is provided. |
| `precomputed_gates` | `torch.Tensor` or `None` | `[R, hc]`, BF16/FP32 | `None` | Optional keyword-only precomputed gate logits (`triton`/`torch_native` only). |
| `impl` | `str` | — | `"auto"` | Keyword-only: `"auto"`, `"tilelang"`, `"triton"`, `"ascendc"`, or `"torch_native"`. |

| Return | Type | Shape | Dtype | Description |
| --- | --- | --- | --- | --- |
| `output` | `torch.Tensor` \| `tuple[torch.Tensor, torch.Tensor]` | `[R, hc * hs]` (or pair) | `torch.bfloat16` | Combined output on `residual.device` (returns `out` when supplied, or `(output, output_normed)` when `norm_weight` is provided). |

## tilelang backend

Available on `arch35` when TileLang-Ascend (CANN 9.2+) is installed, `precomputed_gates is None`,
and `hs` is a multiple of 64 in `[64, 8192]`. Fuses FP32 gate dot-product, gated residual combine,
and optional next-layer Grouped Gemma RMSNorm into a single AIV SimdVF kernel. Explicit
`impl="tilelang"` raises `ValueError` on unsupported shapes.

## triton backend

Computes FP32 gate logits (via split-K / full-row Triton kernels or optional `precomputed_gates`),
gated residual addition, and optional next-layer Grouped Gemma RMSNorm in FP32, storing BF16
outputs. Checks input metadata before launch. Supports arbitrary positive `(hc, hs)`, `out`,
graph capture, and replay after in-place input updates.

## ascendc backend

Projects `gate_logits = F.linear(normed, weight)` in BF16 and
runs `torch.ops.npu.hyper_conn_branch_combine` in FP32 internally, rounding
once to BF16 when writing `out`. Supports power-of-two `hc` in `[1, 8]`,
multiples of 16 up to 4096 for `hs`, and zero-copy pre-allocated `out`.

## torch_native backend

Independent CPU FP64 accuracy reference.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.hyper_conn import hc_combine

residual = torch.randn(32, 8192, device="npu", dtype=torch.bfloat16)
block = torch.randn(32, 2048, device="npu", dtype=torch.bfloat16)
weight = torch.zeros(4, 8192, device="npu", dtype=torch.bfloat16)
y_auto = hc_combine(block, residual, residual, weight, 4, 2048)
y_ascendc = hc_combine(block, residual, residual, weight, 4, 2048, impl="ascendc")
```
