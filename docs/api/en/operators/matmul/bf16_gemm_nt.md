# bf16_gemm_nt

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `deepgemm` | Unsupported | Supported |
| `torch_native` | Unsupported | Supported |

## Signature

```python
from sgl_kernel_npu.operators.matmul import bf16_gemm_nt

def bf16_gemm_nt(x, weight, *, out_dtype=torch.float32, out=None, impl="auto"):
    ...
```

## Parameters and return value

Compute `x @ weight.T` and return a contiguous `[M, N]` matrix. `auto` selects DeepGEMM-Ascend. `torch_native` computes the reference in FP32. An empty batch produces an empty matrix.

`x` and `weight` are contiguous BF16 matrices `[M,K]` and `[N,K]` on the same device. `out_dtype` accepts FP32 (default) or BF16. The optional `out` must be contiguous and match the output shape, device and dtype. The function returns that same buffer.

## Example

```python
import torch
from sgl_kernel_npu.operators.matmul import bf16_gemm_nt

x = torch.randn(32, 256, dtype=torch.bfloat16, device="npu")
w = torch.randn(128, 256, dtype=torch.bfloat16, device="npu")
y = bf16_gemm_nt(x, w)
```

## Test

```bash
pytest tests/python/operators/matmul/test_gemm_nt.py -k bf16_gemm_nt
```
