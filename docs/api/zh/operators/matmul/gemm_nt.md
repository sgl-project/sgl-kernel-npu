# gemm_nt

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `deep_gemm` | 不支持 | 支持 |
| `torch_native` | 不支持 | 支持 |

## 函数原型

```python
from sgl_kernel_npu.operators.matmul import gemm_nt

def gemm_nt(a, b, group_ends=None, *, impl="auto"): ...
```

在 arch35 上，`auto` 选择 `deep_gemm`。

## 功能说明

计算 `A @ B.T`。使用分组权重时，每段连续的输入行与对应分组的权重相乘，结果写入新分配的 BF16 张量。

两个输入均为 BF16 张量，或均为 `(data, scales)`。支持 FP8 × FP8、FP8 × FP4、FP4 × FP4。每个 int8 低四位在前，存放两个 E2M1 值，FP4 的存储宽度为 K/2。FP8 使用 E4M3FN。缩放因子为 FP32 表示的 2 的整数次幂，最后一维每 32 个逻辑元素对应一个缩放因子。反量化时乘以对应的缩放因子。

## 参数

所有输入张量均须连续，位于同一张 NPU 上。

| 名称 | 类型 | 说明 |
| --- | --- | --- |
| `a` | Tensor / pair | 逻辑形状 `[M,K]` 的激活。 |
| `b` | Tensor / pair | 逻辑形状 `[N,K]` 的权重，分组时为 `[G,N,K]`。 |
| `group_ends` | int32 Tensor / None | 默认 `None` 表示普通矩阵乘。分组时传入 `[G]` 非递减的行结束位置，左闭右开，均为 256 的倍数，最后一项为 M。调用方保证设备上的值符合要求。 |
| `impl` | str | `"auto"`（默认）、`"deep_gemm"` 或 `"torch_native"`。 |

## 返回值

| 名称 | 说明 |
| --- | --- |
| `output` | BF16 `[M,N]` |

## deep_gemm

请从本仓库构建并安装 [sgl-deepgemm-ascend](../../../../../python/deep_gemm/operators.md)。后端在首次使用时加载该库，调用 `bf16_gemm_nt` 或 `fp8_fp4_gemm_nt` 或对应的 M 分组接口。

## torch_native

参考实现使用 CPU 计算，结果返回输入所在的 NPU。精度对照时显式选择此后端。

## 调用示例

```python
import torch
from sgl_kernel_npu.operators.matmul import gemm_nt

a = torch.randn(512, 512, device="npu", dtype=torch.bfloat16)
b = torch.randn(2, 1024, 512, device="npu", dtype=torch.bfloat16)
ends = torch.tensor([256, 512], device="npu", dtype=torch.int32)
y = gemm_nt(a, b, ends, impl="auto")
assert y.shape == (512, 1024)
```
