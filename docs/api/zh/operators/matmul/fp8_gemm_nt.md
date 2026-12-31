# fp8_gemm_nt

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `deepgemm` | 不支持 | 支持 |
| `torch_native` | 不支持 | 支持 |

## 函数签名

```python
from sgl_kernel_npu.operators.matmul import fp8_gemm_nt

def fp8_gemm_nt(x, weight, *, impl="auto"):
    ...
```

## 参数及返回值

计算 `x @ weight.T`，返回形状为 `[M, N]` 的连续矩阵。`auto` 选择 DeepGEMM-Ascend，`torch_native` 以 FP32 计算参考结果。M 为零时返回空矩阵。

`x` 和 `weight` 分别传入 `(data, scale)`。数据为连续 E4M3 矩阵，形状分别为 `[M,K]` 和 `[N,K]`。K 必须为 64 的倍数。每连续 32 个元素共享一个 UE8M0 缩放因子，相邻两个因子按低字节、高字节打包为一个 int16。对于 R 行数据，缩放矩阵形状为 `[R,K/64]`，步长为 `(1,R)`。输出为 BF16。

## 示例

```python
import torch
from sgl_kernel_npu.operators.matmul import fp8_gemm_nt

def operand(r):
    data = torch.randn(r, 256, device="npu").to(torch.float8_e4m3fn)
    scales = torch.full((4, r), 0x7F7F, dtype=torch.int16, device="npu").T
    return data, scales

y = fp8_gemm_nt(operand(32), operand(128))
```

## 测试

```bash
pytest tests/python/operators/matmul/test_gemm_nt.py -k fp8_gemm_nt
```
