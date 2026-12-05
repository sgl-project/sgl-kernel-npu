# fused_gdn_verify_rmsnorm

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `tilelang` | 不支持 | 支持 |
| `triton` | 不支持 | 支持 |
| `torch_native` | 支持 | 支持 |
| `ascendc` | 未实现 | 未实现 |

## 函数原型

默认选项为 `auto`，在 `Generation.ARCH35` 上当 TileLang-Ascend 可用时优先选择 `tilelang`（支持 `1 <= k_ver <= 16`、`1 <= NV // NK <= 8`、BF16/FP32 `ssm_states`、可选 `conv_bias` 与可选 `norm_weight`；可通过 `SGL_NPU_DISABLE_TILELANG=1` 或 `SGL_NPU_DISABLE_FUSED_GDN_VERIFY_TILELANG=1` 关闭），否则透明回退到 `triton` 或 `torch_native` 路径。

```python
from sgl_kernel_npu.operators.attention.gdn import fused_gdn_verify_rmsnorm


def fused_gdn_verify_rmsnorm(
    qkvz,
    ba,
    conv_weights_t,
    conv_states,
    A_log,
    dt_bias,
    ssm_states,
    cache_indices,
    norm_weight,
    *,
    batch_size,
    k_ver,
    num_k_heads,
    num_v_heads,
    head_dim=128,
    scale=None,
    eps=1e-6,
    norm_eps=1e-6,
    activation="silu",
    query_start_loc=None,
    workspace=None,
    linear_layer_idx=0,
    conv_bias=None,
    impl="auto",
): ...
```

## 功能说明

在 Ascend 950（`arch35`）上通过单个 28-AIC + 56-AIV 混合核（3 级跨核软件流水线）完整融合投机解码验证块（`1 <= k_ver <= 16`、`1 <= G = NV // NK <= 8`；对 `2 <= k_ver <= 4, G <= 4, (G+1)*k_ver <= 16`、BF16 `ssm_states`、无 `conv_bias` 且有 `norm_weight` 走定制打包快路径，其余情形走 O(1)-UB 通用核）：
1. 跨 `k_ver` token 的深度可分离因果 Conv1D（`kernel_size=4`，支持可选 `conv_bias`，SiLU）及原地 3-DMA `conv_states` 窗口滑动。
2. 按行 `Q/K` L2 归一化、累积对数衰减（`rec_g`）与 `beta = sigmoid(b)`。
3. 批量 `vexp` 与 WY 求逆 `T = (I + L)^{-1}`（小 `k_ver` 纯寄存器 SSA，广义核支持至 `k_ver <= 16`）。
4. 28-AIC 流水线 Cube GEMM（`NOTALLOC_KEEP` 流式读取只读 BF16 或 FP32 `ssm_states`），并按核计算精确迭代数以消除尾波冗余 HBM 流量。
5. 寄存器常驻 `vnew`、硬件 SFU 除法与可选融合门控 RMSNorm 输出（支持 `silu`、`swish`、`sigmoid`，`norm_weight=None` 时输出原始注意力结果）。
6. 将紧凑提交记录 `(rec_k, rec_v, rec_g)` 与 `Out`/`ConvState` 使用 `NORMAL_FV` L2 写策略直接写入 `workspace`。

## 参数与返回值

| 参数 | 类型 | Shape | Dtype | 默认值 | 描述与约束 |
| --- | --- | --- | --- | --- | --- |
| `qkvz` | `torch.Tensor` | `[>= B * k_ver, (2*NK + 2*NV)*128]`（`norm_weight=None` 时也可为 `(2*NK+NV)*128`） | `torch.bfloat16` | 必填 | 连续拼接的 `[Q \| K \| V \| Z]`（或 `[Q \| K \| V]`）投影输出。 |
| `ba` | `torch.Tensor` | `[>= B * k_ver, 2 * NV]` | `torch.bfloat16` | 必填 | 连续拼接的 `[b \| a]` 门控投影输出。 |
| `conv_weights_t` | `torch.Tensor` | `[4, (2*NK + NV)*128]` | `torch.bfloat16` | 必填 | 连续转置的深度可分离 Conv1D 权重。 |
| `conv_states` | `torch.Tensor` | `[NS, k_ver + 2, (2*NK + NV)*128]` | `torch.bfloat16` | 必填 | 连续 Conv1D 状态池，有效槽位原地更新。 |
| `A_log` | `torch.Tensor` | `[NV]` | `torch.bfloat16`、`torch.float32` | 必填 | 每头对数衰减参数。 |
| `dt_bias` | `torch.Tensor` | `[NV]` | `torch.bfloat16`、`torch.float32` | 必填 | 每头衰减偏置参数。 |
| `ssm_states` | `torch.Tensor` | `[NS, NV, 128, 128]` | `torch.bfloat16`、`torch.float32` | 必填 | 连续只读 SSM 状态池。 |
| `cache_indices` | `torch.Tensor` | `[>= B]` | `torch.int32`、`torch.int64` | 必填 | 每条请求的槽位索引（`< 0` 跳过状态更新并清零输出）。 |
| `norm_weight` | `torch.Tensor` 或 `None` | `[128]` | `torch.bfloat16`、`torch.float32` | 必填 | 可选 RMSNorm 权重向量（`None` 时跳过门控 RMSNorm）。 |
| `batch_size` | `int` | — | — | 必填 | 请求批次大小 `B`。 |
| `k_ver` | `int` | — | — | 必填 | 验证宽度（`tilelang` 支持 `1 <= k_ver <= 16`；`triton` 支持 `2 <= k_ver <= 16`）。 |
| `num_k_heads` | `int` | — | — | 必填 | Q/K 头数（`tilelang` 支持 `1 <= NV // NK <= 8`）。 |
| `num_v_heads` | `int` | — | — | 必填 | V 头数（须整除 `num_k_heads`）。 |
| `head_dim` | `int` | — | — | `128` | 单头维度（仅支持 `128`）。 |
| `scale` | `float` 或 `None` | — | — | `None` | Q 缩放系数（默认 `128 ** -0.5`）。 |
| `eps` | `float` | — | — | `1e-6` | Q/K L2Norm epsilon。 |
| `norm_eps` | `float` | — | — | `1e-6` | RMSNorm epsilon。 |
| `activation` | `str` | — | — | `"silu"` | 输出门控激活函数：`"silu"`、`"swish"` 或 `"sigmoid"`。 |
| `query_start_loc` | `torch.Tensor` 或 `None` | `[>= B + 1]` | `torch.int32`、`torch.int64` | `None` | 可选累积偏移；空行（`qsl[b+1] <= qsl[b]`）跳过状态写入并清零输出。 |
| `workspace` | `FusedGDNVerifyWorkspace` 或 `None` | — | — | `None` | 可选静态多层工作区。 |
| `linear_layer_idx` | `int` | — | — | `0` | 在 `workspace` 中的层索引。 |
| `conv_bias` | `torch.Tensor` 或 `None` | `[(2*NK + NV)*128]` | `torch.bfloat16`、`torch.float32` | `None` | 可选深度可分离 Conv1D 偏置向量。 |
| `impl` | `str` | — | — | `"auto"` | 仅限关键字参数；可选 `"auto"`、`"tilelang"`（`ARCH35`）、`"triton"`（`ARCH35`）、`"torch_native"`。 |

| 返回值 | 类型 | Shape | Dtype | 描述与约束 |
| --- | --- | --- | --- | --- |
| `out` | `torch.Tensor` | `[B * k_ver, NV * 128]` | `torch.bfloat16` | 连续门控 RMSNorm 验证输出（填充/空槽位为 `0`）。 |
| `rec_k` | `torch.Tensor` | `[B, k_ver, NK, 128]` | `torch.bfloat16` | 归一化 K 提交记录。 |
| `rec_v` | `torch.Tensor` | `[B, k_ver, NV, 128]` | `torch.bfloat16` | WY 创新向量提交记录。 |
| `rec_g` | `torch.Tensor` | `[B, k_ver, NV]` | `torch.float32` | 累积对数衰减提交记录。 |

## tilelang 后端

- 注册于 `Generation.ARCH35`（Ascend 950）。28-AIC + 56-AIV 3 级跨核流水混合核，按核精确迭代数、寄存器常驻 `vnew`、硬件 SFU 除法，以及面向 `ConvState`/`Out`/`RecK`/`RecV`/`RecG` 的 `NORMAL_FV` L2 写策略。

## triton 后端

- 串联 `fused_conv1d_gdn_verify` 与 `fused_rmsnorm_gated_strided_z` 的双算子回退路径。

## torch_native 后端

- 独立的 FP32 PyTorch 参考实现，与逐步单 token GDN decode + 门控 RMSNorm 数学等价。
