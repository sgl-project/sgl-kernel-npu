# gemm_nt

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `deep_gemm` | Unsupported | Supported |
| `torch_native` | Unsupported | Supported |

## Signature

```python
from sgl_kernel_npu.operators.matmul import gemm_nt

def gemm_nt(a, b, group_ends=None, *, impl="auto"): ...
```

`auto` selects `deep_gemm` on arch35.

## Description

Compute `A @ B.T`. With grouped weights, each contiguous row interval uses the corresponding weight matrix. The operation returns a fresh BF16 tensor.

Use BF16 tensors for both operands or pass two `(data, scales)` pairs. Supported pairs are FP8 × FP8, FP8 × FP4 and FP4 × FP4. FP4 uses two E2M1 values per int8, low nibble first. The stored K dimension is halved. FP8 uses E4M3FN. Scales are FP32 powers of two with one entry per 32 logical elements along the last axis. Multiply by the scale to dequantize.

## Parameters

Pass contiguous tensors on the same NPU.

| Name | Type | Description |
| --- | --- | --- |
| `a` | Tensor / pair | Logical `[M,K]` activations. |
| `b` | Tensor / pair | Logical `[N,K]` weights or `[G,N,K]` for G groups. |
| `group_ends` | int32 Tensor / None | Default `None` selects dense GEMM. For grouped GEMM provide `[G]` nondecreasing exclusive row ends, all multiples of 256, ending at M. The caller supplies the values on device. |
| `impl` | str | `"auto"` (default), `"deep_gemm"` or `"torch_native"`. |

## Returns

| Name | Description |
| --- | --- |
| `output` | BF16 `[M,N]` |

## deep_gemm

Build and install [sgl-deepgemm-ascend](../../../../../python/deep_gemm/operators.md) from this repository. The backend loads it on first use and calls `bf16_gemm_nt` or `fp8_fp4_gemm_nt` or their M-grouped variants.

## torch_native

The reference computes on CPU and returns the result on the input NPU. Select it explicitly for correctness checks.

## Example

```python
import torch
from sgl_kernel_npu.operators.matmul import gemm_nt

a = torch.randn(512, 512, device="npu", dtype=torch.bfloat16)
b = torch.randn(2, 1024, 512, device="npu", dtype=torch.bfloat16)
ends = torch.tensor([256, 512], device="npu", dtype=torch.int32)
y = gemm_nt(a, b, ends, impl="auto")
assert y.shape == (512, 1024)
```
