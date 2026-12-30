# qsa_sparse_attention

## Hardware support

| impl | arch22 | arch35 |
| --- | --- | --- |
| `tilelang` | Unsupported | Supported |
| `triton` | Supported | Supported |
| `auto` | Supported | Supported |
| `torch_native` | Supported | Supported |

## Signature

`auto` → `tilelang` on `arch35` when `tilelang` is installed and alignment/GQA constraints are satisfied (`64 <= D <= 256`, `D % 64 == 0`, `group = Hq // Hkv` is `<= 16` or divisible by a factor in `2..16`), otherwise `triton`.

```python
from sgl_kernel_npu.operators.attention import qsa_sparse_attention

def qsa_sparse_attention(q, k, v, slots, softmax_scale=None, *, impl="auto"):
    ...
```

## Description

Sparse GQA over physical `slots[R, S]`. Supports contiguous BF16 `Q[R, Hq, D]` and `K/V[N, Hkv, D]` for arbitrary `Hq >= 1`, `Hkv >= 1` (`Hq % Hkv == 0`), `1 <= D <= 512`, and arbitrary slot width `S >= 0`. Returns contiguous BF16 shaped as `Q`; all-padding rows (or `S == 0`) return zero. `softmax_scale=None` or numeric zero selects `D**-0.5`.

Nonnegative slots must be below `N`; duplicate slots retain duplicate contributions. `Q` and `slots` may have row gaps, while `K/V` must be contiguous pool views. All tensors are on the same NPU. Inputs are not modified; zero rows return empty output.

For each query head, select its GQA key/value head and the keys named by `slots`, then compute `softmax(scale * QK.T) @ V`. The independent oracle computes selected-key attention in CPU FP64 and rounds directly to BF16.

## Parameters and return value

| Parameter | Type | Shape / dtype | Default | Constraints |
| --- | --- | --- | --- | --- |
| `q` | Tensor | [R, Hq, D], BF16 | required | NPU; `Hq % Hkv == 0`, `1 <= D <= 512`; last dimension contiguous; row/head gaps allowed. |
| `k / v` | Tensor | [N, Hkv, D], BF16 | required | Contiguous pools on `q.device`; storage offsets allowed. |
| `slots` | Tensor | [R, S], int32 | required | Same NPU, contiguous columns, `S >= 0`; negative means padding; nonnegative values `< N`. |
| `softmax_scale` | float or None | — | None | `None` and numeric zero select `D**-0.5`. |
| `impl` | str | — | "auto" | Keyword-only: `auto`, `tilelang`, `triton`, `torch_native`. |

| Return | Type | Shape | Dtype | Device / layout |
| --- | --- | --- | --- | --- |
| `output` | Tensor | `q.shape` | BF16 | Input device; contiguous, newly allocated. |

## tilelang

Available on `arch35` when TileLang-Ascend (CANN 9.2+) is installed. Uses a pre-scan SimdVF kernel plus a pipelined Cube+Vector MixedKernel for 64-aligned head dimensions `64 <= D <= 256` and GQA groups factorizable into sub-groups `<= 16` (with `q`/`k`/`v`/`slots` element counts `<= 2^31 - 1`). Explicit `impl="tilelang"` raises `ValueError` on unsupported shapes instead of falling back.

## triton

Checks input metadata before launch. Supports graph capture and replay after in-place input updates. On `arch35`, GQA groups `6 <= Hq // Hkv <= 16` with `D in {64, 128, 256, 512}` use the two-loop Cube GQA kernel; other shapes and `arch22` use the vector sparse path.

## torch_native

Independent CPU FP64 reference; returns results to the input device. Use outside graph capture. Select explicitly with `impl="torch_native"`.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.attention import qsa_sparse_attention

q = torch.randn(1, 16, 256, device="npu", dtype=torch.bfloat16)
k = torch.randn(16, 2, 256, device="npu", dtype=q.dtype)
v = torch.randn_like(k)
slots = torch.full((1, 2051), -1, device="npu", dtype=torch.int32)
slots[:, :16] = torch.arange(16, device="npu", dtype=torch.int32)
y = qsa_sparse_attention(q, k, v, slots, impl="auto")
```
