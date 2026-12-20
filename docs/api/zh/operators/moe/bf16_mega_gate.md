# bf16_mega_gate

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `deep_gemm` | 不支持 | 支持 |
| `torch_native` | 不支持 | 支持 |

## 函数原型

```python
from sgl_kernel_npu.operators.moe import bf16_mega_gate

def bf16_mega_gate(x, weight, topk, bias=None, routed_scaling_factor=1.0, *, impl="auto"): ...
```

在 arch35 上，`auto` 选择 `deep_gemm`。

## 功能说明

融合路由投影和专家选择。令 `s = sqrt(softplus(x @ weight.T))`，每行按 `s + bias` 选出前 k 个专家。返回的权重为 `s_i * routed_scaling_factor / (sum(selected s) + 1e-20)`，归一化使用加偏置前的分数。下游无需再次乘路由系数。共享专家单独处理。

## 参数

所有输入张量均须连续，位于同一张 NPU 上。

| 名称 | 类型 | 说明 |
| --- | --- | --- |
| `x` | BF16 Tensor | `[T,H]`，T ≤ 2²⁰，H 为 128 的正整数倍。 |
| `weight` | BF16 Tensor | `[E,H]`，E 为 4 的倍数，范围为 4 到 512。 |
| `topk` | int | 取值范围为 1 到 `min(E,32)`。 |
| `bias` | FP32 Tensor / None | `[E]`，只参与排序。默认 `None`。 |
| `routed_scaling_factor` | float | 有限的路由系数，默认 `1.0`。 |
| `impl` | str | `"auto"`（默认）、`"deep_gemm"` 或 `"torch_native"`。 |

## 返回值

| 名称 | 说明 |
| --- | --- |
| `output` | `(ids, weights)` 分别为 int64 逻辑专家编号和 FP32 权重，形状均为 `[T,topk]`。按位置配对，顺序和同分时的选择不作保证。 |

## deep_gemm

请从本仓库构建并安装 [sgl-deepgemm-ascend](../../../../../python/deep_gemm/operators.md)。后端在首次使用时加载该库，调用 `bf16_mega_gate`。

## torch_native

参考实现使用 CPU 计算，结果返回输入所在的 NPU。精度对照时显式选择此后端。

## 调用示例

```python
import torch
from sgl_kernel_npu.operators.moe import bf16_mega_gate

x = torch.randn(288, 5120, device="npu", dtype=torch.bfloat16)
w = torch.randn(384, 5120, device="npu", dtype=torch.bfloat16)
ids, weights = bf16_mega_gate(x, w, 6, routed_scaling_factor=1.5, impl="auto")
assert ids.shape == weights.shape == (288, 6)
```
