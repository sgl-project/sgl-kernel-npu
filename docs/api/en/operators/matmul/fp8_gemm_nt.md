# fp8_gemm_nt

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `deepgemm` | Unsupported | Supported |
| `torch_native` | Unsupported | Supported |

## Signature

```python
from sgl_kernel_npu.operators.matmul import fp8_gemm_nt

def fp8_gemm_nt(x, weight, *, impl="auto"):
    ...
```

## Parameters and return value

Compute `x @ weight.T` and return a contiguous `[M, N]` matrix. `auto` selects DeepGEMM-Ascend. `torch_native` computes the reference in FP32. An empty batch produces an empty matrix.

Pass both operands as `(data, scale)`. Data are contiguous E4M3 matrices `[M,K]` and `[N,K]`. K must be divisible by 64. Each 32 consecutive values share one UE8M0 exponent. Each int16 word holds two adjacent exponents, low byte first. For R data rows, use scales of shape `[R,K/64]` with strides `(1,R)`. Output is BF16.

## Example

```python
import torch
from sgl_kernel_npu.operators.matmul import fp8_gemm_nt

def operand(r):
    data = torch.randn(r, 256, device="npu").to(torch.float8_e4m3fn)
    scales = torch.full((4, r), 0x7F7F, dtype=torch.int16, device="npu").T
    return data, scales

y = fp8_gemm_nt(operand(32), operand(128))
```

## Test

```bash
pytest tests/python/operators/matmul/test_gemm_nt.py -k fp8_gemm_nt
```
