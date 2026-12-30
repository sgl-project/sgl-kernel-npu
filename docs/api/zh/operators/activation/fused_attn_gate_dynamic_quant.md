# fused_attn_gate_dynamic_quant

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `ascendc` | 支持 | 不支持 |
| `torch_native` | 支持 | 未验证 |

## 函数原型

在 `arch22`（`Ascend910B` 与 `Ascend910_93`）上，默认选项 `auto` 与 `ascendc` 注册到同一入口，不提供自动回退。

```python
from sgl_kernel_npu.operators.activation import fused_attn_gate_dynamic_quant

def fused_attn_gate_dynamic_quant(attn_out, gate, *, impl="auto"):
    ...
```

## 功能说明

将注意力输出的逐元素 Sigmoid 门控乘法与逐行对称动态 INT8 量化融合为单次核函数调用：

$$
Y_t = \operatorname{flatten}(A_t) \odot \sigma\!\big(\operatorname{flatten}(G_t)\big) \in \mathbb{R}^{W}
$$

$$
s_t = \begin{cases}
\max_j |Y_{t,j}| / 127, & \max_j |Y_{t,j}| > 10^{-12}, \\
10^{-12}, & \max_j |Y_{t,j}| \le 10^{-12},
\end{cases}
\qquad
Q_{t,j} = \operatorname{clamp}_{[-127, 127]}\!\left(\operatorname{rint}\!\left(\operatorname{cast}_{\mathrm{fp16}}\!\left(\frac{Y_{t,j}}{s_t}\right)\right)\right)
$$

当 $\max_j |Y_{t,j}| \le 10^{-12}$ 时输出 $Q_{t,j} = 0$。`gate` 同时支持二维 `[rows, width]` 视图与零拷贝跨步三维切片 `[rows, num_heads, head_dim]`（例如融合投影中按头交错排布的查询门控切片），无需在下游 W8A8 `o_proj` 前额外执行 `.reshape().contiguous()` 拷贝。

## 参数与返回值

| 参数 | 类型 | Shape | Dtype | 默认值 | 描述与约束 |
| --- | --- | --- | --- | --- | --- |
| `attn_out` | `torch.Tensor` | `[rows, width]` 或 `[rows, num_heads, head_dim]` | `torch.bfloat16`、`torch.float16` | 必填 | NPU 上的连续注意力输出张量；展平行宽 `width` 必须为 `[32, 8192]` 内 32 的倍数。 |
| `gate` | `torch.Tensor` | `[rows, width]` 或 `[rows, num_heads, head_dim]` | `torch.bfloat16`、`torch.float16` | 必填 | 与 `attn_out` 同设备且展平行宽一致的门控张量。`ascendc` 下二维 `gate` 要求 `stride(1) == 1` 且当 `rows > 1` 时 `stride(0) >= width` 为 16 的倍数；三维 `gate` 要求 `head_dim % 16 == 0`、`stride(2) == 1`、`stride(1) >= head_dim` 为 16 的倍数且不超过 16 位 DMA 块步长上限，同时当 `rows > 1` 时 `stride(0)` 为 16 的倍数。 |
| `impl` | `str` | — | — | `"auto"` | 仅限关键字参数；可选 `"auto"`、`"ascendc"`、`"torch_native"`。 |

| 返回值 | 类型 | Shape | Dtype | 描述与约束 |
| --- | --- | --- | --- | --- |
| `y_q` | `torch.Tensor` | `[rows, width]` | `torch.int8` | 与 `attn_out` 同设备的连续量化输出张量。 |
| `y_scale` | `torch.Tensor` | `[rows]` | `torch.float32` | 与 `attn_out` 同设备的连续逐行反量化缩放因子。 |

输入张量不得启用梯度，算子不会原地修改任何输入。

## ascendc 后端

- 注册于 `arch22`（`SUPPORTED_ARCHS 2201`，覆盖 `Ascend910B` 与 `Ascend910_93`），按运行设备实际 AIV 核数动态划分行任务。
- 当 `gate` 为非连续三维切片 `[rows, num_heads, head_dim]` 时通过硬件二维跨步 DMA 直接搬入片上，省去独立的 `contiguous()`、`sigmoid`、`mul` 与 `dynamic_quant` 启动及中间显存读写。

## torch_native 后端

- 独立的 PyTorch 参考实现，以 FP32 计算 `attn_out * sigmoid(gate)` 并执行逐行对称 INT8 量化，不调用 Ascend C 核函数。
- `sigmoid` 超越函数近似差异可能导致半整数舍入边界处出现至多 $\pm 1$ 个 INT8 步长的差异。

## 调用示例

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.activation import fused_attn_gate_dynamic_quant

rows, num_heads, head_dim = 16, 16, 256
attn_out = torch.randn(rows, num_heads, head_dim, device="npu", dtype=torch.bfloat16)
qgate_kv = torch.randn(rows, num_heads * 2 * head_dim + 512, device="npu", dtype=torch.bfloat16)
gate = qgate_kv[:, : num_heads * 2 * head_dim].view(rows, num_heads, 2 * head_dim)[..., head_dim:]

y_q, y_scale = fused_attn_gate_dynamic_quant(attn_out, gate)
y_q_ref, y_scale_ref = fused_attn_gate_dynamic_quant(attn_out, gate, impl="torch_native")
torch.testing.assert_close(y_scale, y_scale_ref, rtol=5e-3, atol=1e-6)
assert (y_q.int() - y_q_ref.int()).abs().max().item() <= 1
```
