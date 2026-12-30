# softfp8_w8a16_grouped_matmul

## Hardware support

| Implementation | arch22 (2201) | arch35 (3510) |
| --- | --- | --- |
| `ascendc` | Supported | Unsupported |
| `torch_native` | Supported | Unverified |

`auto` selects `ascendc` on arch22 (2201) without silent fallback.

## Signature

```python
from sgl_kernel_npu.operators.matmul import softfp8_w8a16_grouped_matmul

def softfp8_w8a16_grouped_matmul(
    mat1, mat2, scale, group_list, out_dtype="bf16", *, impl="auto"
):
    ...
```

The function takes contiguous ND tensors and returns a newly allocated BF16 tensor of shape `[M, N]`.

## Description

Compute a grouped BF16 activation times blockwise-scaled Soft-FP8 E4M3FN weight matrix product along the `M` (token) dimension, with cumulative expert boundaries given by `group_list`:

$$
\widetilde{W}_{g,k,n} = \mathrm{bf16}\!\left(\mathrm{fp8\_e4m3fn}(W_{g,k,n}) \cdot S_{g,\lfloor k/128 \rfloor, \lfloor n/128 \rfloor}\right), \qquad
Y_{m,n} = \mathrm{bf16}\!\left(\sum_{k=0}^{K-1} X_{m,k}\,\widetilde{W}_{g,k,n}\right) \quad \text{for } m \in [p_{g-1}, p_g),
$$

where $p_{-1} = 0$ and $p_g = \text{group\_list}[g]$. Empty groups ($p_g = p_{g-1}$) are skipped.

## Parameters and return value

| Parameter | Type | Shape | Dtype | Default | Description and constraints |
| --- | --- | --- | --- | --- | --- |
| `mat1` | Tensor | `[M, K]` | BF16 | Required | Contiguous ND token activations partitioned along `M`; `K >= 1`, `M >= 0`. |
| `mat2` | Tensor | `[G, K, N]` | UINT8 | Required | Contiguous ND raw FP8 E4M3FN expert weights; `G >= 1`, `N >= 1`. |
| `scale` | Tensor | `[G, ceil(K / 128), ceil(N / 128)]` | FP32 | Required | Contiguous ND per-expert per-`128 x 128` block dequantization scales. |
| `group_list` | Tensor | `[G]` | INT64 | Required | Contiguous 1D non-decreasing cumulative end row indices for each group, satisfying `0 <= group_list[0] <= ... <= group_list[G - 1] == M`. |
| `out_dtype` | str | — | — | `"bf16"` | Output dtype name; currently accepts `"bf16"` or `"bfloat16"`. |
| `impl` | str | — | — | `"auto"` | Keyword-only. Supports `auto`, `ascendc`, and `torch_native`. |

| Return value | Type | Shape | Dtype | Side effects |
| --- | --- | --- | --- | --- |
| Result | Tensor | `[M, N]` | BF16 | Newly allocated contiguous output tensor. |

All input tensors must share the same device and be contiguous. `G`, `M`, `K`, and `N` must fit `uint32_t`, with `G >= 1`, `K >= 1`, and `N >= 1`. Expert prefix sums in `group_list` must stay within `[0, M]` in non-decreasing order with `group_list[G - 1] == M` (all zeros when `M == 0`). When `M == 0`, an empty `[0, N]` BF16 tensor is returned. `ascendc` requires an arch22 (2201) NPU and a base (non-fractal) storage format (such as `ND` or `NCHW`).

## ascendc backend

The Torch adapter launches the bundled CANN/ACLNN operator on the current NPU stream. Host tiling selects the B-strip reuse or standard ping-pong schedule and workspace size from `(G, M, N, K)` and the device AIC core count. Empty experts are skipped in all paths; the cached B-strip reuse path (`G <= 512`) sorts active groups in descending-M order (LPT), the standard cached ping-pong path (`G <= 512`) schedules two buckets (heavy `M > 128` before light `0 < M <= 128`), and the `G > 512` fallback walks experts in group-index order.

## torch_native backend

This implementation iterates over non-empty groups defined by `group_list`, decodes each active expert's raw `uint8` FP8 E4M3FN weights to FP32, applies its `128 x 128` block scales in FP32, casts weights to BF16, computes the slice matmul in FP32, and writes the BF16 output rows. Different accumulation orders can cause small numerical differences within BF16 tolerance.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.matmul import softfp8_w8a16_grouped_matmul

group_sizes = [0, 16, 32, 8]
g, m, k, n = len(group_sizes), sum(group_sizes), 256, 256
x = torch.randn(m, k, dtype=torch.bfloat16, device="npu")
w_u8 = (torch.randn(g, k, n) * 0.5).to(torch.float8_e4m3fn).view(torch.uint8).to("npu")
scale = (torch.rand(g, (k + 127) // 128, (n + 127) // 128, dtype=torch.float32) + 1e-3).to("npu")
group_list = torch.cumsum(torch.tensor(group_sizes, dtype=torch.int64), dim=0).to("npu")

output = softfp8_w8a16_grouped_matmul(x, w_u8, scale, group_list, impl="ascendc")
reference = softfp8_w8a16_grouped_matmul(x, w_u8, scale, group_list, impl="torch_native")
torch.testing.assert_close(output, reference, atol=1e-2, rtol=1e-2)
```

## Build and test

From the repository root (with `third_party/catlass` initialized), build and install the single-operator wheel, then run the operator tests on an arch22 (2201) NPU.

```bash
python3 setup.py --make-clean --arch-version 2201 --ops softfp8_w8a16_grouped_matmul \
  --artifact wheel --without-third-party -j 8
python3 -m pip install --force-reinstall --no-deps output/sgl_kernel_npu-*.whl

python3 -m pytest tests/python/operators/matmul/test_softfp8_w8a16_grouped_matmul.py \
  --impl=ascendc --impl-ref=torch_native --enable-perf=false -v -rs
```
