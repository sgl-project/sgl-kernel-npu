# hc_mix

## Hardware support

arch22 is split because the two members of that family are validated
differently. A3 means Ascend910_93 series, A2 means Ascend910B series.

| Implementation | arch22 A3 | arch22 A2 | arch35 |
| --- | --- | --- | --- |
| `tilelang` | Unsupported | Unsupported | Supported |
| `triton` | Supported | Unverified | Supported |
| `triton_cube` | Supported on Ascend910_9362 only | Unsupported | Unsupported |
| `ascendc` | Supported | Unverified | Unsupported |
| `auto` | Supported | Unverified | Supported |
| `torch_native` | Supported | Unverified | Supported |

`auto` prefers `tilelang` on `arch35` when TileLang-Ascend is installed,
`return_extra_rows == 0`, and `hs` is a multiple of 64 in `[64, 8192]`, and
otherwise selects the generalized `triton` path on both `arch22` and `arch35`.
Explicit `impl="ascendc"` uses the CANN/ACLNN AIV operators
`hyper_conn_scaled_silu` and `hyper_conn_branch_mix` (`SUPPORTED_ARCHS 2201`)
with BF16 `F.linear` projections; arch35 rejects `impl="ascendc"` via
`UnsupportedGenerationError` in the registry.

## Signature

```python
from sgl_kernel_npu.operators.hyper_conn import hc_mix

def hc_mix(x, down, up, hc, hs, *, return_extra_rows=0, impl="auto"):
    ...
```

## Description

Compute the low-rank sigmoid-gated branch average over a packed `[rows, hc * hs]`
normalized residual for positive integers `(hc, hs, low_rank)`:

```text
t   = (x @ down[:low_rank].T) / hc
h   = t * sigmoid(t)
g   = sigmoid(h @ up.T)
out = sum_c (g[:, c, :] * x[:, c, :]) / hc
```

All tensors are on the same NPU. Inputs are not modified; zero rows return empty
output. When `return_extra_rows > 0`, `down` carries extra trailing rows and the
operator returns `(out, extra)` where `extra = x @ down[low_rank : low_rank + return_extra_rows].T`.

## Parameters and return value

| Parameter | Type | Shape / dtype | Default | Constraints |
| --- | --- | --- | --- | --- |
| `x` | `torch.Tensor` | `[R, hc * hs]`, BF16 | Required | Contiguous NPU input. |
| `down` | `torch.Tensor` | `[low_rank, hc * hs]` (or `[>= low_rank + return_extra_rows, hc * hs]`), BF16 | Required | Contiguous on `x.device`; `ascendc` requires `low_rank` multiple of 16 in `[16, 4096]`. |
| `up` | `torch.Tensor` | `[hc * hs, low_rank]`, BF16 | Required | Contiguous on `x.device`; `ascendc` also accepts pre-converted `FRACTAL_NZ`. |
| `hc` | `int` | — | Required | Positive integer (`ascendc` requires power of two in `[1, 8]`). |
| `hs` | `int` | — | Required | Positive integer (`ascendc` requires multiple of 16 in `[16, 4096]`). |
| `return_extra_rows` | `int` | — | `0` | Optional keyword-only non-negative integer (`triton`/`torch_native` only). |
| `impl` | `str` | — | `"auto"` | Keyword-only: `"auto"`, `"tilelang"`, `"triton"`, `"triton_cube"`, `"ascendc"`, or `"torch_native"`. |

| Return | Type | Shape | Dtype | Description |
| --- | --- | --- | --- | --- |
| `output` | `torch.Tensor` \| `tuple[torch.Tensor, torch.Tensor]` | `[R, hs]` (or `([R, hs], [R, return_extra_rows])`) | `torch.bfloat16` | Newly allocated contiguous output on `x.device`. |

## tilelang backend

Available on `arch35` when TileLang-Ascend (CANN 9.2+) is installed, `return_extra_rows == 0`,
and `hs` is a multiple of 64 in `[64, 8192]`. Small batches (`R <= 32`) with 16-aligned
`low_rank <= 512` use fused Cube MixedKernels that apply scaled-SiLU and sigmoid directly
to the FP32 GEMM accumulators before BF16 rounding; larger batches combine BF16 `F.linear`
with TileLang SimdVF kernels (rounding between stages). Explicit `impl="tilelang"` raises
`ValueError` on unsupported shapes.

## triton backend

Runs BF16 `F.linear` down/up projections with fused FP32-internal scaled-SiLU and
weighted-sum reduction kernels. Between stages, `proj = F.linear(x, down)`, the
scaled-SiLU output `activated`, and `gates = F.linear(activated, up)` are each
rounded to BF16; only the internal scaled-SiLU evaluation and final weighted-sum
reduction stay in FP32 before rounding the final output to BF16. Checks input
metadata before launch. Supports arbitrary positive `(hc, hs, low_rank)`, optional
`return_extra_rows`, graph capture, and replay after in-place input updates.

## triton_cube backend

This opt-in implementation replaces the first projection for contiguous BF16 ND
inputs with 8, 16, 32 or 64 rows, `hc=4`, `hs=2048`, low rank 256 and no extra
rows. Each output tile accumulates in FP32 and stores BF16. Graph replay reads
the current weights. The `auto` selection is unchanged.

## ascendc backend

Runs `F.linear` projections in BF16 (accepting both ND and
pre-converted `FRACTAL_NZ` `up` weights) and evaluates each AIV vector stage
(`hyper_conn_scaled_silu`, `hyper_conn_branch_mix`) in FP32, rounding to BF16
at stage output boundaries. Supports power-of-two `hc` in `[1, 8]` and
multiples of 16 up to 4096 for `hs` and `low_rank`.

## torch_native backend

Independent CPU FP64 accuracy reference.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.hyper_conn import can_use_hc_mix_cube, hc_mix

x = torch.randn(32, 8192, device="npu", dtype=torch.bfloat16)
down = torch.zeros(256, 8192, device="npu", dtype=torch.bfloat16)
up = torch.zeros(8192, 256, device="npu", dtype=torch.bfloat16)
y_auto = hc_mix(x, down, up, 4, 2048)
if can_use_hc_mix_cube(x, down, up, 4, 2048):
    y_cube = hc_mix(x, down, up, 4, 2048, impl="triton_cube")
y_ascendc = hc_mix(x, down, up, 4, 2048, impl="ascendc")
```
