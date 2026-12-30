# fused_gdn_rmsnorm_gated_quant

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `ascendc` | 支持 | 不支持 |
| `torch_native` | 支持 | 未验证 |

## 函数原型

在 `arch22`（`Ascend910B` 与 `Ascend910_93`）上，默认选项 `auto` 与 `ascendc` 注册到同一入口，不提供自动回退。

```python
from sgl_kernel_npu.operators.norm import fused_gdn_rmsnorm_gated_quant

def fused_gdn_rmsnorm_gated_quant(
    x,
    z,
    weight,
    eps=1e-6,
    activation="swish",
    in_scale=1.0,
    *,
    impl="auto",
):
    ...
```

## 功能说明

对三维 Gated DeltaNet（GDN）注意力输出按头执行分组 RMS 归一化（固定头维 $D = 128$）与门控激活（`swish`/`silu` 或 `sigmoid`），并在同一核函数内将每行展平向量 `[num_heads * 128]` 动态量化为对称 INT8，供下游 W8A8 线性层（如 `out_proj`）直接使用。

设第 $t$ 行、第 $h \in \{0, \dots, H-1\}$ 头、第 $d \in \{0, \dots, 127\}$ 维缩放输入为 $\tilde{X}_{t,h,d} = s_{\mathrm{in}} X_{t,h,d}$：

$$
r_{t,h} = \frac{1}{\sqrt{\frac{1}{128}\sum_{d=0}^{127} \tilde{X}_{t,h,d}^{2} + \varepsilon}}
$$

$$
Y_{t,h,d} = \tilde{X}_{t,h,d} \cdot r_{t,h} \cdot w_d \cdot g(Z_{t,h,d}), \quad
g(z) = \begin{cases}
\sigma(z), & \text{activation} = \text{"sigmoid"}, \\
z \cdot \sigma(z), & \text{activation} \in \{\text{"swish"}, \text{"silu"}\}.
\end{cases}
$$

令展平行向量 $Y_t \in \mathbb{R}^{128H}$，行最大绝对值 $m_t = \max_j |Y_{t,j}|$，逐行对称动态 INT8 量化定义为：

$$
s_t = \begin{cases}
m_t / 127, & m_t > 10^{-12}, \\
10^{-12}, & m_t \le 10^{-12},
\end{cases}
\qquad
Q_{t,j} = \operatorname{clamp}_{[-127, 127]}\!\left(\operatorname{rint}\!\left(\operatorname{cast}_{\mathrm{fp16}}\!\left(\frac{Y_{t,j}}{s_t}\right)\right)\right)
$$

当 $m_t \le 10^{-12}$ 时输出 $Q_{t,j} = 0$。

## 参数与返回值

| 参数 | 类型 | Shape | Dtype | 默认值 | 描述与约束 |
| --- | --- | --- | --- | --- | --- |
| `x` | `torch.Tensor` | `[rows, num_heads, 128]` | `torch.bfloat16`、`torch.float16` | 必填 | NPU 上的按头输入激活；`num_heads` 必须为 `[2, 48]` 内的偶数。`ascendc` 要求 `stride(1) == 128`、`stride(2) == 1`，且当 `rows > 1` 时 `stride(0) >= num_heads * 128` 并为 16 的倍数。 |
| `z` | `torch.Tensor` | `[rows, num_heads, 128]` | `torch.bfloat16`、`torch.float16` | 必填 | 与 `x` 同设备、同形状的门控张量；支持满足与 `x` 相同对齐约束的跨步切片视图。 |
| `weight` | `torch.Tensor` | `[128]` | `torch.bfloat16`、`torch.float16`、`torch.float32` | 必填 | 与 `x` 同设备的一维连续 RMSNorm 权重向量。 |
| `eps` | `float` | — | — | `1e-6` | 加到每头均方值上的非负有限稳定项。 |
| `activation` | `str` | — | — | `"swish"` | 门控激活函数，支持 `"swish"`、`"silu"` 或 `"sigmoid"`。 |
| `in_scale` | `float` | — | — | `1.0` | RMSNorm 前在 FP32 精度下乘到 `x` 上的有限标量系数。 |
| `impl` | `str` | — | — | `"auto"` | 仅限关键字参数；可选 `"auto"`、`"ascendc"`、`"torch_native"`。 |

| 返回值 | 类型 | Shape | Dtype | 描述与约束 |
| --- | --- | --- | --- | --- |
| `y_q` | `torch.Tensor` | `[rows, num_heads * 128]` | `torch.int8` | 与 `x` 同设备的连续量化输出张量。 |
| `y_scale` | `torch.Tensor` | `[rows]` | `torch.float32` | 与 `x` 同设备的连续逐行反量化缩放因子。 |

输入张量不得启用梯度，算子不会原地修改任何输入。

## ascendc 后端

- 注册于 `arch22`（`SUPPORTED_ARCHS 2201`，覆盖 `Ascend910B` 与 `Ascend910_93`），按运行设备实际 AIV 核数动态划分行任务。
- 在向量单元上一次性完成所有头的均方归约与硬件块广播，直接零拷贝读取按行跨步的 `x` 和 `z` 切片并在片上完成动态 INT8 量化。

## torch_native 后端

- 独立的 PyTorch 参考实现，按 FP32 公式计算分组门控 RMSNorm 与逐行动态 INT8 量化，不调用 Ascend C 核函数。
- 超越函数近似与归约顺序差异可能导致量化舍入边界处出现至多 $\pm 1$ 个 INT8 步长的误差。

## 调用示例

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.norm import fused_gdn_rmsnorm_gated_quant

x = torch.randn(16, 32, 128, device="npu", dtype=torch.bfloat16)
z = torch.randn(16, 32, 128, device="npu", dtype=torch.bfloat16)
weight = torch.ones(128, device="npu", dtype=torch.float32)

y_q, y_scale = fused_gdn_rmsnorm_gated_quant(x, z, weight, eps=1e-6, activation="swish")
y_q_ref, y_scale_ref = fused_gdn_rmsnorm_gated_quant(
    x, z, weight, eps=1e-6, activation="swish", impl="torch_native"
)
torch.testing.assert_close(y_scale, y_scale_ref, rtol=5e-3, atol=1e-6)
assert (y_q.int() - y_q_ref.int()).abs().max().item() <= 1
```
