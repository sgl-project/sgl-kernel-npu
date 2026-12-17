# grouped_gemma_rmsnorm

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
`out is None`, `x` is 2-D with `weight.numel() == x.shape[1]`, and `group_size`
is a multiple of 64 in `[64, 16384]`; otherwise it selects the generalized
single-pass `triton` backend on both `arch22` and `arch35`. The explicit
`ascendc` backend uses the CANN/ACLNN `hyper_conn_grouped_norm` operator
(`SUPPORTED_ARCHS 2201`), which compiles for both `ascend910b` (A2) and
`ascend910_93` (A3) and rejects arch35 via `UnsupportedGenerationError` in the
operator registry. A2 is marked `Unverified` because hardware CI covers A3 only.

## Signature

```python
from typing import Optional
import torch
from sgl_kernel_npu.operators.norm import grouped_gemma_rmsnorm

def grouped_gemma_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    group_size: Optional[int] = None,
    eps: float = 1e-6,
    out: Optional[torch.Tensor] = None,
    *,
    impl: str = "auto",
) -> torch.Tensor:
    ...
```

`can_use_grouped_gemma_rmsnorm(x, weight, group_size)` is retained in the same
module to check the legacy `4x2560` shape contract.

## Description

RMS-normalize fixed-width groups along the last dimension of `x` and scale by
`1 + weight` in float32, rounding once to BF16 when writing the output:

```text
inv    = rsqrt(mean(x_g^2) + eps)
out[g, d] = bf16((x_g[d] * inv) * (1 + weight[(g * group_size + d) % weight.numel()]))
```

`g` indexes groups and `d` indexes columns within a group (`0 <= d < group_size`).

`triton` supports arbitrary positive group widths dividing `x.shape[-1]`,
shared (`[group_size]`) or per-branch cycling weights, `>= 2-D` contiguous
inputs, and zero-copy pre-allocated `out` buffers. `ascendc` supports group
widths that are multiples of 8 up to 4096, shared or per-branch cycling weights,
2-D/3-D contiguous inputs, and zero-copy pre-allocated `out` buffers.

## Parameters and return value

| Parameter | Type | Shape / dtype | Default | Constraints |
| --- | --- | --- | --- | --- |
| `x` | `torch.Tensor` | `[..., N]`, BF16 | Required | Contiguous NPU tensor (`ndim >= 2`); `N` divisible by `group_size`. |
| `weight` | `torch.Tensor` | `[W]`, BF16 | Required | Contiguous 1-D tensor on `x.device`; `W` is a positive multiple of `group_size` whose period divides the group count. |
| `group_size` | `int` or `None` | — | `None` | Positive integer dividing `N` (`None` uses `x.shape[-1]`); `ascendc` requires a multiple of 8 in `[8, 4096]`. |
| `eps` | `float` | — | `1e-6` | Positive finite float32-representable stability term. |
| `out` | `torch.Tensor` or `None` | `x.shape`, BF16 | `None` | Optional contiguous NPU buffer not aliasing or overlapping `x` or `weight`. |
| `impl` | `str` | — | `"auto"` | Keyword-only: `"auto"`, `"tilelang"`, `"triton"`, `"ascendc"`, or `"torch_native"`. |

| Return | Type | Shape | Dtype | Description |
| --- | --- | --- | --- | --- |
| `output` | `torch.Tensor` | `x.shape` | `torch.bfloat16` | Normalized output on `x.device`; returns `out` when supplied. |

## tilelang backend

Available on `arch35` when TileLang-Ascend (CANN 9.2+) is installed, `x`/`weight`
are contiguous BF16 (`x` 2-D with `weight.shape == (x.shape[1],)`), and
`group_size` is a multiple of 64 in `[64, 16384]`. Runs a single-pass AIV SimdVF
kernel. Explicit `impl="tilelang"` raises `ValueError` on unsupported shapes.

## triton backend

Checks input metadata before launch. Runs a fused single-pass Triton kernel
(tiled fallback for `group_size > 4096`) reading BF16 weights live with inline
`+ 1.0`. Supports arbitrary positive `(G, D)`, periodic weights, `>= 2-D` inputs,
zero-copy `out`, graph capture, and replay after in-place input updates.

## ascendc backend

Explicit arch22 CANN/ACLNN AIV kernel
(`torch.ops.npu.hyper_conn_grouped_norm`) with Ascend910_9382 tuned block
tables, general widths up to 4096, and zero-copy `out` support. Graph-capturable.

## torch_native backend

Independent CPU FP64 accuracy reference.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.norm import grouped_gemma_rmsnorm

x = torch.randn(32, 8192, device="npu", dtype=torch.bfloat16)
weight = torch.zeros(8192, device="npu", dtype=torch.bfloat16)
y_auto = grouped_gemma_rmsnorm(x, weight, 2048, 1e-6)
y_ascendc = grouped_gemma_rmsnorm(x, weight, 2048, 1e-6, impl="ascendc")
```
