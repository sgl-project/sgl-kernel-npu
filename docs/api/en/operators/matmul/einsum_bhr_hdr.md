# einsum_bhr_hdr

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `deep_gemm` | Unsupported | Supported |
| `torch_native` | Unsupported | Supported |

## Signature

```python
from sgl_kernel_npu.operators.matmul import einsum_bhr_hdr

def einsum_bhr_hdr(a, b, *, impl="auto"): ...
```

`auto` selects `deep_gemm` on arch35.

## Description

Apply a different projection to each head. `Y[b,h,d] = sum_r A[b,h,r] * B[h,d,r]`. This forward projection contracts the last dimension of each operand.

Use BF16 tensors for both operands or pass two `(data, scales)` pairs. Both data tensors must use FP8. FP8 uses E4M3FN. Scales are FP32 powers of two with one entry per 32 logical elements along the last axis. Multiply by the scale to dequantize.

## Parameters

Pass contiguous tensors on the same NPU.

| Name | Type | Description |
| --- | --- | --- |
| `a` | Tensor / pair | Activations `[B,H,R]`. |
| `b` | Tensor / pair | Per-head weights `[H,D,R]`. |
| `impl` | str | `"auto"` (default), `"deep_gemm"` or `"torch_native"`. |

## Returns

| Name | Description |
| --- | --- |
| `output` | BF16 `[B,H,D]` |

## deep_gemm

Build and install [sgl-deepgemm-ascend](../../../../../python/deep_gemm/operators.md) from this repository. The backend loads it on first use and calls `einsum` or `fp8_einsum`.

## torch_native

The reference computes on CPU and returns the result on the input NPU. Select it explicitly for correctness checks.

## Example

```python
import torch
from sgl_kernel_npu.operators.matmul import einsum_bhr_hdr

a = torch.randn(32, 128, 512, device="npu", dtype=torch.bfloat16)
b = torch.randn(128, 128, 512, device="npu", dtype=torch.bfloat16)
y = einsum_bhr_hdr(a, b, impl="auto")
assert y.shape == (32, 128, 128)
```
