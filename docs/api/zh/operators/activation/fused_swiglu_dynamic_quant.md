# fused_swiglu_dynamic_quant

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `ascendc` | 支持 | 不支持 |
| `torch_native` | 支持 | 未验证 |

## 函数原型

在 `arch22`（`Ascend910B` 与 `Ascend910_93`）上，默认选项 `auto` 与 `ascendc` 注册到同一入口，不提供自动回退。

```python
from sgl_kernel_npu.operators.activation import fused_swiglu_dynamic_quant

def fused_swiglu_dynamic_quant(x, *, impl="auto"):
    ...
```

## 功能说明

对稠密 MLP 或共享专家（Shared Expert）MLP 的 `gate_up` 拼接投影张量 `[..., 2 * C]` 执行对半切分 SwiGLU 激活，并在单次核函数内将长度为 $C$ 的每一行动态量化为对称 INT8，供下游 W8A8 `down_proj` 直接消费。

将展平第 $t$ 行的最后一维对半切分为 $G_t = X_{t, 0:C}$ 与 $U_t = X_{t, C:2C}$：

$$
Y_{t,j} = \big(G_{t,j} \cdot \sigma(G_{t,j})\big) \cdot U_{t,j}, \qquad j \in \{0, \dots, C-1\}
$$

$$
s_t = \begin{cases}
\max_j |Y_{t,j}| / 127, & \max_j |Y_{t,j}| > 10^{-12}, \\
10^{-12}, & \max_j |Y_{t,j}| \le 10^{-12},
\end{cases}
\qquad
Q_{t,j} = \operatorname{clamp}_{[-127, 127]}\!\left(\operatorname{rint}\!\left(\operatorname{cast}_{\mathrm{fp16}}\!\left(\frac{Y_{t,j}}{s_t}\right)\right)\right)
$$

当 $\max_j |Y_{t,j}| \le 10^{-12}$ 时输出 $Q_{t,j} = 0$。

## 参数与返回值

| 参数 | 类型 | Shape | Dtype | 默认值 | 描述与约束 |
| --- | --- | --- | --- | --- | --- |
| `x` | `torch.Tensor` | `[..., 2 * C]` | `torch.bfloat16`、`torch.float16` | 必填 | NPU 上的连续张量，维度数至少为 2。前 `C` 列为 `gate`，后 `C` 列为 `up`；`C` 必须为 `[128, 18432]` 内 `128` 的倍数。 |
| `impl` | `str` | — | — | `"auto"` | 仅限关键字参数；可选 `"auto"`、`"ascendc"`、`"torch_native"`。 |

| 返回值 | 类型 | Shape | Dtype | 描述与约束 |
| --- | --- | --- | --- | --- |
| `y_q` | `torch.Tensor` | `[..., C]` | `torch.int8` | 与 `x` 同设备的连续量化输出张量。 |
| `y_scale` | `torch.Tensor` | `[...]` | `torch.float32` | 与 `x` 同设备的连续逐词元反量化缩放因子。 |

输入张量不得启用梯度，算子不会原地修改任何输入。

## ascendc 后端

- 注册于 `arch22`（`SUPPORTED_ARCHS 2201`，覆盖 `Ascend910B` 与 `Ascend910_93`），按运行设备实际 AIV 核数动态划分行任务。
- 根据设备实际 UB 容量自适应选择分块读取粒度，将整行 FP32 激活结果保留在 UB 内，通过单次整行向量量化与单次连续 DMA 写出消除逐分块写回开销。

## torch_native 后端

- 独立的 PyTorch 参考实现，以 FP32 计算 `F.silu(gate) * up` 并完成逐行对称 INT8 量化，不调用 Ascend C 核函数。
- `silu` 超越函数近似差异可能导致半整数舍入边界处出现至多 $\pm 1$ 个 INT8 步长的差异。

## 调用示例

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.activation import fused_swiglu_dynamic_quant

x = torch.randn(32, 2048, device="npu", dtype=torch.bfloat16)
y_q, y_scale = fused_swiglu_dynamic_quant(x)
y_q_ref, y_scale_ref = fused_swiglu_dynamic_quant(x, impl="torch_native")

torch.testing.assert_close(y_scale, y_scale_ref, rtol=5e-3, atol=1e-6)
assert (y_q.int() - y_q_ref.int()).abs().max().item() <= 1
```
