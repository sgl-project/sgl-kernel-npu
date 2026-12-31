# bf16_gemm_nt

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `deepgemm` | 不支持 | 支持 |
| `torch_native` | 不支持 | 支持 |

## 函数签名

```python
from sgl_kernel_npu.operators.matmul import bf16_gemm_nt

def bf16_gemm_nt(x, weight, *, out_dtype=torch.float32, out=None, impl="auto"):
    ...
```

## 参数及返回值

计算 `x @ weight.T`，返回形状为 `[M, N]` 的连续矩阵。`auto` 选择 DeepGEMM-Ascend，`torch_native` 以 FP32 计算参考结果。M 为零时返回空矩阵。

`x` 和 `weight` 是同一设备上的连续 BF16 矩阵，形状分别为 `[M,K]` 和 `[N,K]`。`out_dtype` 支持 FP32（默认）和 BF16。可传入同设备、同形状、同输出类型的连续 `out` 复用显存。

## 示例

```python
import torch
from sgl_kernel_npu.operators.matmul import bf16_gemm_nt

x = torch.randn(32, 256, dtype=torch.bfloat16, device="npu")
w = torch.randn(128, 256, dtype=torch.bfloat16, device="npu")
y = bf16_gemm_nt(x, w)
```

## 测试

```bash
pytest tests/python/operators/matmul/test_gemm_nt.py -k bf16_gemm_nt
```
