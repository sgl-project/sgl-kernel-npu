# fused_gate_sigmoid_mul_add

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 支持 | 支持 |
| `torch_native` | 支持 | 支持 |

## 函数原型

省略 `impl` 或传入 `"auto"` 时，选择 `"triton"`。

```python
from sgl_kernel_npu.operators.activation import fused_gate_sigmoid_mul_add

def fused_gate_sigmoid_mul_add(
    hidden_states,
    gate_weight,
    shared_output,
    final_hidden_states,
    *,
    impl="auto",
):
    ...
```

## 功能说明

将 MoE 共享专家的标量门控投影、Sigmoid 缩放与残差累加融合为单个原地算子。对输入 $H, S, R \in \mathbb{R}^{N \times D}$ 与门控权重 $w \in \mathbb{R}^{D}$：

$$
R_{n,j} \leftarrow R_{n,j} + S_{n,j} \cdot \sigma\left(\sum_{k=0}^{D-1} H_{n,k} w_k\right), \qquad
\sigma(z) = \frac{1}{1 + e^{-z}}.
$$

归约与逐元素计算均在 FP32 中完成，最终转回 `final_hidden_states.dtype`。

## 参数与返回值

| 参数 | 类型 | 形状 | 数据类型 | 默认值 | 说明与约束 |
| --- | --- | --- | --- | --- | --- |
| `hidden_states` | `torch.Tensor` | `[N, D]` | `torch.float32`、`torch.float16`、`torch.bfloat16` | 必填 | NPU 输入隐状态，`N = 0` 或 `D = 0` 时直接返回，支持非连续输入。 |
| `gate_weight` | `torch.Tensor` | `[D]`、`[1, D]` 或任意满足 `numel == D` 的形状 | `torch.float32`、`torch.float16`、`torch.bfloat16` | 必填 | 同设备共享专家门控投影向量（`numel == D`），独立校验数据类型（支持混合精度）。 |
| `shared_output` | `torch.Tensor` | `[N, D]` | `torch.float32`、`torch.float16`、`torch.bfloat16` | 必填 | 同设备未加门控的共享专家 MLP 输出，独立校验数据类型（支持混合精度），支持非连续输入。 |
| `final_hidden_states` | `torch.Tensor` | `[N, D]` | `torch.float32`、`torch.float16`、`torch.bfloat16` | 必填 | 同设备路由专家输出张量，原地累加更新（支持非连续输入并原地写回）。 |
| `impl` | `str` | — | — | `"auto"` | 仅关键字参数，支持 `"auto"`、`"triton"`、`"torch_native"`。 |

返回 `None`（结果原地写入 `final_hidden_states`）。
