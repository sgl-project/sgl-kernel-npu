# fused_gdn_decode_rmsnorm

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `tilelang` | 支持 | 支持 |
| `torch_native` | 支持 | 支持 |

## 函数原型

默认选项为 `auto`，在 `Generation.ARCH35`（`TileLang-Ascend`）与 `Generation.ARCH22`（`tilelang-mlir-ascend` / NPUIR）上当对应后端可用时优先选择 `tilelang`（可通过 `SGL_NPU_DISABLE_TILELANG=1`、`SGL_NPU_DISABLE_FUSED_GDN_DECODE=1` 或 `SGL_NPU_DISABLE_FUSED_GDN_DECODE_TILELANG=1` 关闭），否则透明回退到 `torch_native`。

```python
from sgl_kernel_npu.operators.attention.gdn import fused_gdn_decode_rmsnorm


def fused_gdn_decode_rmsnorm(
    projected_states_qkvz,
    projected_states_ba,
    conv_weights_t,
    conv_state,
    ssm_state,
    cache_indices,
    A_log,
    dt_bias,
    norm_weight,
    num_k_heads,
    num_v_heads,
    scale=None,
    norm_eps=1e-6,
    activation="silu",
    conv_bias=None,
    *,
    impl="auto",
): ...
```

## 功能说明

在 Ascend 950（`arch35`）与 Ascend 910B/A2/A3（`arch22`）上通过单个持久化 AIV kernel 将单 token Gated DeltaNet decode 完整融合：
1. 深度可分离因果 Conv1D（`kernel_size=4`，支持可选 `conv_bias`，SiLU）与原地 3-DMA `conv_state` 窗口滑动（支持 `win_len >= 3`）。
2. 按行 `Q/K` L2 归一化（含 `scale` 缩放）及 GDN 门控（`decay`、`beta`）。
3. BF16 或 FP32 `ssm_state`（`[NS, NV, 128, 128]`）上的原地 Gated Delta Rule 循环状态更新。
4. 可选融合门控 RMSNorm 输出（`norm_weight != None`）：`RMSNorm(o, norm_weight, norm_eps) * gate(z)`（支持 `silu`、`swish`、`sigmoid`），`norm_weight=None` 时直接输出原始注意力结果。

对于填充行（`cache_indices[b] < 0`），不修改 `conv_state` 与 `ssm_state`，并确定性地将 `out[b]` 清零。

## 参数与返回值

| 参数 | 类型 | Shape | Dtype | 默认值 | 描述与约束 |
| --- | --- | --- | --- | --- | --- |
| `projected_states_qkvz` | `torch.Tensor` | `[B, (2*NK + 2*NV)*128]`（`norm_weight=None` 时也可为 `(2*NK+NV)*128`） | `torch.bfloat16` | 必填 | 连续拼接的 `[Q \| K \| V \| Z]`（或 `[Q \| K \| V]`）投影输出。 |
| `projected_states_ba` | `torch.Tensor` | `[B, 2*NV]` | `torch.bfloat16` | 必填 | 连续拼接的 `[b \| a]` 门控投影输出。 |
| `conv_weights_t` | `torch.Tensor` | `[4, (2*NK + NV)*128]` | `torch.bfloat16` | 必填 | 连续转置的深度可分离 Conv1D 权重。 |
| `conv_state` | `torch.Tensor` | `[NS, >=3, (2*NK + NV)*128]` | `torch.bfloat16` | 必填 | 连续 Conv1D 状态池，原地更新尾部 3 行窗口。 |
| `ssm_state` | `torch.Tensor` | `[NS, NV, 128, 128]` | `torch.bfloat16`、`torch.float32` | 必填 | 连续 SSM 状态池，原地更新。 |
| `cache_indices` | `torch.Tensor` | `[B]` | `torch.int32`、`torch.int64` | 必填 | 每条请求的槽位索引（`< 0` 跳过状态更新并清零输出）。 |
| `A_log` | `torch.Tensor` | `[NV]` | `torch.bfloat16`、`torch.float32` | 必填 | 每头对数衰减参数。 |
| `dt_bias` | `torch.Tensor` | `[NV]` | `torch.bfloat16`、`torch.float32` | 必填 | 每头衰减偏置参数。 |
| `norm_weight` | `torch.Tensor` 或 `None` | `[128]` | `torch.bfloat16`、`torch.float32` | 必填（可传 `None`） | 连续 RMSNorm 权重向量；显式传入 `None` 时跳过门控 RMSNorm 并返回原始 `[B, NV * 128]` 输出（此时 `projected_states_qkvz` 可为 `[B, (2*NK + NV)*128]` 或 `[B, (2*NK + 2*NV)*128]`）。 |
| `num_k_heads` | `int` | — | — | 必填 | Q/K 头数（要求 `1 <= NV // NK <= 8`）。 |
| `num_v_heads` | `int` | — | — | 必填 | V 头数（须整除 `num_k_heads`）。 |
| `scale` | `float` 或 `None` | — | — | `None` | Q 缩放系数（默认 `128 ** -0.5`）。 |
| `norm_eps` | `float` | — | — | `1e-6` | RMSNorm epsilon。 |
| `activation` | `str` | — | — | `"silu"` | 输出门控激活函数：`"silu"`、`"swish"` 或 `"sigmoid"`。 |
| `conv_bias` | `torch.Tensor` 或 `None` | `[(2*NK + NV)*128]` | `torch.bfloat16`、`torch.float32` | `None` | 可选深度可分离 Conv1D 偏置向量。 |
| `impl` | `str` | — | — | `"auto"` | 仅限关键字参数；可选 `"auto"`、`"tilelang"`（`ARCH22` 与 `ARCH35`）或 `"torch_native"`。 |

| 返回值 | 类型 | Shape | Dtype | 描述与约束 |
| --- | --- | --- | --- | --- |
| `out` | `torch.Tensor` | `[B, NV * 128]` | `torch.bfloat16` | 连续门控 RMSNorm 输出（填充槽位为 `0`）。 |

## tilelang 后端

- **`Generation.ARCH35`（Ascend 950 / `dav-3510`）**：依赖 `TileLang-Ascend`（`tile-ai/tilelang-ascend`，含 `tilelang/ascend/language/simd.py`）、`bisheng`、`ld.lld` 与 CANN 9.2+（`c_api/asc_simd.h`）。56-AIV 跨全部 `(iters * G)` 头连续 2 级软件流水线，对大状态使用 `NOTALLOC_KEEP`/`NOTALLOC_CI` 流式访存、对 `ConvState`/`Out` 使用 `NORMAL_FV` L2 写策略，并结合硬件 SFU 除法与双行代数延迟隐藏。
- **`Generation.ARCH22`（Ascend 910B / A2 / A3 / `dav-c220`）**：依赖 `tilelang-mlir-ascend`（`target="npuir"`，含 `tilelang/language/customize_npuir.py`）与 `bishengir-compile`。在独立子进程中编译以避免与 CANN TBE `libtvm.so` 的 TVM PackedFunc 符号冲突，运行时加载缓存的独立 C++ 扩展执行单次持久化 AIV 核（`TILE_V=32` 分块，融合 Conv1D 原地窗口滑动、Q/K L2Norm、GDN 门控、BF16/FP32 SSM 更新与可选门控 RMSNorm）。

## torch_native 后端

- 独立的 FP32 PyTorch 参考实现，原地更新 `conv_state` 与 `ssm_state`。
