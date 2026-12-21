# softfp8_w8a16_matmul

## Hardware support

| Implementation | arch22 (2201) | arch35 (3510) |
| --- | --- | --- |
| `ascendc` | Supported | Unsupported |
| `torch_native` | Supported | Unverified |

`auto` selects `ascendc` on arch22 (2201) without silent fallback.

## Signature

```python
from sgl_kernel_npu.operators.matmul import softfp8_w8a16_matmul

def softfp8_w8a16_matmul(mat1, mat2, scale, out_dtype="bf16", *, impl="auto"):
    ...
```

The function takes contiguous ND tensors and returns a newly allocated BF16 tensor of shape `[M, N]`.

## Description

Compute a BF16 activation times blockwise-scaled Soft-FP8 E4M3FN weight matrix product with FP32 accumulation:

$$
\widetilde{W}_{k,n} = \mathrm{bf16}\!\left(\mathrm{fp8\_e4m3fn}(W_{k,n}) \cdot S_{\lfloor k/128 \rfloor, \lfloor n/128 \rfloor}\right), \qquad
Y_{m,n} = \mathrm{bf16}\!\left(\sum_{k=0}^{K-1} X_{m,k}\,\widetilde{W}_{k,n}\right).
$$

Weights are stored as raw FP8 E4M3FN bit patterns in `uint8` and scaled per `128 x 128` `(K, N)` block in FP32 before conversion to BF16 for matrix multiplication.

## Parameters and return value

| Parameter | Type | Shape | Dtype | Default | Description and constraints |
| --- | --- | --- | --- | --- | --- |
| `mat1` | Tensor | `[M, K]` | BF16 | Required | Contiguous ND activation matrix; `K >= 1`, `M >= 0`. |
| `mat2` | Tensor | `[K, N]` | UINT8 | Required | Contiguous ND raw FP8 E4M3FN weight bits; `N >= 1`. |
| `scale` | Tensor | `[ceil(K / 128), ceil(N / 128)]` | FP32 | Required | Contiguous ND per-`128 x 128` block dequantization scales. |
| `out_dtype` | str | — | — | `"bf16"` | Output dtype name; currently accepts `"bf16"` or `"bfloat16"`. |
| `impl` | str | — | — | `"auto"` | Keyword-only. Supports `auto`, `ascendc`, and `torch_native`. |

| Return value | Type | Shape | Dtype | Side effects |
| --- | --- | --- | --- | --- |
| Result | Tensor | `[M, N]` | BF16 | Newly allocated contiguous output tensor. |

All input tensors must share the same device and be contiguous. `M`, `K`, and `N` must fit `uint32_t`, with `K >= 1` and `N >= 1`. When `M == 0`, an empty `[0, N]` BF16 tensor is returned. `ascendc` requires an arch22 (2201) NPU and a base (non-fractal) storage format (such as `ND` or `NCHW`).

## ascendc backend

The Torch adapter dispatches the bundled CANN/ACLNN operator on the current NPU stream. Host tiling selects the execution strategy and workspace size from `(M, N, K)` and the device AIC core count, supporting L2-resident B-strip reuse, small-M Split-K, and large-K K-chunked B-strip reuse with cooperative AIV reduction.

## torch_native backend

This implementation decodes raw `uint8` FP8 E4M3FN bits to FP32, applies the `128 x 128` block scales in FP32, casts weights to BF16, computes the matrix product in FP32, and casts the output to BF16. Because accumulation order differs from the cube engine, small numerical differences within BF16 tolerance can occur.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.matmul import softfp8_w8a16_matmul

m, k, n = 16, 256, 256
x = torch.randn(m, k, dtype=torch.bfloat16, device="npu")
w_u8 = (torch.randn(k, n) * 0.5).to(torch.float8_e4m3fn).view(torch.uint8).to("npu")
scale = (torch.rand((k + 127) // 128, (n + 127) // 128, dtype=torch.float32) + 1e-3).to("npu")

output = softfp8_w8a16_matmul(x, w_u8, scale, impl="ascendc")
reference = softfp8_w8a16_matmul(x, w_u8, scale, impl="torch_native")
torch.testing.assert_close(output, reference, atol=1e-2, rtol=1e-2)
```

## Build and test

From the repository root (with `third_party/catlass` initialized), build and install the single-operator wheel, then run the operator tests on an arch22 (2201) NPU.

```bash
python3 setup.py --make-clean --arch-version 2201 --ops softfp8_w8a16_matmul \
  --artifact wheel --without-third-party -j 8
python3 -m pip install --force-reinstall --no-deps output/sgl_kernel_npu-*.whl

python3 -m pytest tests/python/operators/matmul/test_softfp8_w8a16_matmul.py \
  --impl=ascendc --impl-ref=torch_native --enable-perf=false -v -rs
```
