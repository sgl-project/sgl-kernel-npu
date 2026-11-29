# moe_w8a8_active_grouped_matmul

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `ascendc` | 支持 | 不支持 |
| `torch_native` | 支持 | 不支持 |

## 函数签名

`auto` 选择 `ascendc`。

```python
from sgl_kernel_npu.operators.moe import moe_w8a8_active_grouped_matmul


def moe_w8a8_active_grouped_matmul(
    x,
    x_scale,
    w13_weight,
    w13_scale,
    w2_weight,
    w2_scale,
    group_list,
    group_list_type=1,
    full_row_min_tiles=0,
    block_dim=0,
    *,
    impl="auto",
): ...
```

## 功能描述

对重排后的 token 激活执行两阶段 W8A8 混合专家（MoE）MLP 计算，并在设备侧直接跳过空专家（无需主机同步）。

对每个拥有正 token 数 $c_e > 0$ 的活跃专家 $e \in [0, E)$（对应连续输入行 $X_e \in \mathbb{Z}_8^{c_e \times K}$）：

1. **Gate/Up 分组矩阵乘与反量化**：
   $$G_e, U_e = \text{split}\!\left(\text{float32}(X_e W_{13,e}) \odot (\text{x\_scale}_e \cdot \text{w13\_scale}_e)\right), \quad G_e, U_e \in \mathbb{R}^{c_e \times K_2}$$
2. **SwiGLU 激活与逐 token 对称动态 INT8 量化**：
   $$H_e = (G_e \odot \sigma(G_e)) \odot U_e, \quad s_e = \frac{\max_j |H_{e,\cdot,j}|}{127}, \quad \hat{H}_e = \text{round\_to\_int8}(H_e / s_e)$$
3. **Down 投影矩阵乘与 BF16 反量化**：
   $$Y_e = \text{bfloat16}\!\left(\text{float32}(\hat{H}_e W_{2,e}) \odot (s_e \cdot \text{w2\_scale}_e)\right) \in \mathbb{BF16}^{c_e \times N_2}$$

超出 $\sum_e c_e$ 的尾部行（例如图捕获中的填充槽位）将填充为 `0`。

## 参数与返回值

所有张量必须位于同一 NPU 设备，且在其逻辑布局或打包布局下保持连续。

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `x` | Tensor | 必填 | INT8 `[M, K]` 重排后的输入 token 激活（`0 <= M <= 65535`，`K` 为 `[64, 7168]` 内 64 的倍数）。 |
| `x_scale` | Tensor | 必填 | FP32 `[M]` 或 `[M, 1]` 逐 token 输入量化缩放因子。 |
| `w13_weight` | Tensor | 必填 | INT8 `[E, K, 2 * K2]`（`FRACTAL_NZ` 格式）或 5 维打包 `zN` `[E, (2 * K2) // 32, K // 16, 16, 32]`，其中 `K2` 取值属于 `{128, 160, 256, 320, 512, 640, 768, 1024}`。 |
| `w13_scale` | Tensor | 必填 | FP32 `[E, 2 * K2]` Gate/Up 逐通道权重量化缩放因子。 |
| `w2_weight` | Tensor | 必填 | INT8 `[E, K2, N2]`（`FRACTAL_NZ` 格式）或 5 维打包 `zN` `[E, N2 // 32, K2 // 16, 16, 32]`，其中 `N2` 为 `[512, 7168]` 内 512 的倍数。 |
| `w2_scale` | Tensor | 必填 | FP32 `[E, N2]` Down 投影逐通道权重量化缩放因子。 |
| `group_list` | Tensor | 必填 | INT32 或 INT64 `[E]` 专家 token 计数或前缀和（`1 <= E <= 1024`，且 `E + ceil(M / 16) <= 2048`）。 |
| `group_list_type` | int | `1` | `1` 表示每专家 token 计数；`0` 表示累积前缀和。 |
| `full_row_min_tiles` | int | `0` | W2 尾波按列切分到多 Cube 核的 tile 阈值；`0` 表示自动取 `(aic_cores * 2) // 3`。 |
| `block_dim` | int | `0` | W13 与 W2 阶段使用的 AI Cube 核数；`0` 表示使用全部可用 Cube 核。 |
| `impl` | str | `"auto"` | 实现选择（`"auto"`、`"ascendc"` 或 `"torch_native"`）。 |

| 返回值 | 类型 | 说明 |
| --- | --- | --- |
| `out` | Tensor | BF16 `[M, N2]` 专家层输出激活张量。 |

## ascendc 后端

- 在设备侧扫描 `group_list` 构建紧凑的活跃专家 tile 描述符表，跳过空专家且无 D2H 同步（兼容 NPU 图捕获）。
- 在 20-AIC 与 24-AIC 的 `arch22` 架构目标上采用双缓冲 Cube/Vector 流水执行 W13 + SwiGLU + 动态 INT8 量化及流式 W2 + BF16 反量化。

## torch_native 后端

- 将 `FRACTAL_NZ` 或 5 维 `zN` 权重解包为 `[E, K, N]`，逐活跃专家计算精确 `INT32` 矩阵乘、FP32 SwiGLU、逐 token 对称动态 INT8 量化与 BF16 反量化。

## 示例

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.moe import moe_w8a8_active_grouped_matmul

m, k, k2, n2, experts = 12, 2048, 512, 2048, 128
x = torch.randint(-32, 32, (m, k), dtype=torch.int8, device="npu")
x_scale = torch.full((m,), 0.02, dtype=torch.float32, device="npu")
w13 = torch_npu.npu_format_cast(
    torch.randint(-32, 32, (experts, k, 2 * k2), dtype=torch.int8, device="npu"), 29
)
w13_scale = torch.full((experts, 2 * k2), 0.01, dtype=torch.float32, device="npu")
w2 = torch_npu.npu_format_cast(
    torch.randint(-32, 32, (experts, k2, n2), dtype=torch.int8, device="npu"), 29
)
w2_scale = torch.full((experts, n2), 0.01, dtype=torch.float32, device="npu")
group_list = torch.zeros(experts, dtype=torch.int64, device="npu")
group_list[3] = 7
group_list[41] = 5

out = moe_w8a8_active_grouped_matmul(
    x, x_scale, w13, w13_scale, w2, w2_scale, group_list, group_list_type=1, impl="ascendc"
)
```
