# fused_gdn_verify_rmsnorm

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `tilelang` | 支持 | 支持 |
| `torch_native` | 支持 | 支持 |

## 函数原型

默认选项为 `auto`，在 `Generation.ARCH35`（`TileLang-Ascend`）与 `Generation.ARCH22`（`tilelang-mlir-ascend` / NPUIR）上当对应后端可用时优先选择 `tilelang`（BF16 `ssm_states` 支持 `1 <= k_ver <= 16`，FP32 `ssm_states` 支持 `1 <= k_ver <= 8`，`1 <= NV // NK <= 8`，支持可选 `conv_bias` 与可选 `norm_weight`；可通过 `SGL_NPU_DISABLE_TILELANG=1` 或 `SGL_NPU_DISABLE_FUSED_GDN_VERIFY_TILELANG=1` 关闭），否则透明回退到 `torch_native`。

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

在 Ascend 950（`arch35`）与 Ascend 910B/A2/A3（`arch22`）上通过单次核启动完整融合投机解码验证块（BF16 `ssm_states` 支持 `1 <= k_ver <= 16`，FP32 `ssm_states` 支持 `1 <= k_ver <= 8`，`1 <= G = NV // NK <= 8`）：
1. 跨 `k_ver` token 的深度可分离因果 Conv1D（`kernel_size=4`，支持可选 `conv_bias`，SiLU）及原地 `conv_states` 窗口滑动。
2. 按行 `Q/K` L2 归一化、累积对数衰减（`rec_g`）与 `beta = sigmoid(b)`。
3. 基于只读 BF16 或 FP32 `ssm_states` 的多 token 投机验证状态计算（`arch35` 上采用 WY 求逆 + 28-AIC 流水线 Cube GEMM；`arch22` 上采用分块 AIV 递推）。
4. 可选融合门控 RMSNorm 输出（支持 `silu`、`swish`、`sigmoid`，`norm_weight=None` 时输出原始 `[B * k_ver, NV * 128]` 结果）。
5. 将紧凑提交记录 `(rec_k, rec_v, rec_g)` 直接写入 `workspace`（`workspace is None` 时新分配张量返回）。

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
| `k_ver` | `int` | — | — | 必填 | 验证宽度（`1 <= k_ver <= 16`）。 |
| `num_k_heads` | `int` | — | — | 必填 | Q/K 头数（`tilelang` 支持 `1 <= NV // NK <= 8`）。 |
| `num_v_heads` | `int` | — | — | 必填 | V 头数（须整除 `num_k_heads`）。 |
| `head_dim` | `int` | — | — | `128` | 单头维度（仅支持 `128`）。 |
| `scale` | `float` 或 `None` | — | — | `None` | Q 缩放系数（默认 `128 ** -0.5`）。 |
| `eps` | `float` | — | — | `1e-6` | Q/K L2Norm epsilon。 |
| `norm_eps` | `float` | — | — | `1e-6` | RMSNorm epsilon。 |
| `activation` | `str` | — | — | `"silu"` | 输出门控激活函数：`"silu"`、`"swish"` 或 `"sigmoid"`。 |
| `query_start_loc` | `torch.Tensor` 或 `None` | `[>= B + 1]` | `torch.int32`、`torch.int64` | `None` | 可选累积偏移；空行（`qsl[b+1] <= qsl[b]`）跳过状态写入并清零输出。 |
| `workspace` | `FusedGDNVerifyWorkspace` 或 `None` | — | — | `None` | 可选静态多层工作区，通过 `create_gdn_verify_workspace()` 创建并写入 `linear_layer_idx` 层槽位。 |
| `linear_layer_idx` | `int` | — | — | `0` | 在 `workspace` 中的层索引。 |
| `conv_bias` | `torch.Tensor` 或 `None` | `[(2*NK + NV)*128]` | `torch.bfloat16`、`torch.float32` | `None` | 可选深度可分离 Conv1D 偏置向量。 |
| `impl` | `str` | — | — | `"auto"` | 仅限关键字参数；可选 `"auto"`、`"tilelang"`（`ARCH22` 与 `ARCH35`）或 `"torch_native"`。 |

| 返回值 | 类型 | Shape | Dtype | 描述与约束 |
| --- | --- | --- | --- | --- |
| `out` | `torch.Tensor` | `[B * k_ver, NV * 128]` | `torch.bfloat16` | 连续门控 RMSNorm 验证输出（填充/空槽位为 `0`）。 |
| `rec_k` | `torch.Tensor` | `[B, k_ver, NK, 128]` | `torch.bfloat16` | 归一化 K 提交记录。 |
| `rec_v` | `torch.Tensor` | `[B, k_ver, NV, 128]` | `torch.bfloat16` | WY 创新向量提交记录。 |
| `rec_g` | `torch.Tensor` | `[B, k_ver, NV]` | `torch.float32` | 累积对数衰减提交记录。 |

## 工作区辅助接口（`create_gdn_verify_workspace`）

可通过 `create_gdn_verify_workspace()` 创建跨全部线性注意力层复用的 `FusedGDNVerifyWorkspace`，便于后续通过单次 `fused_gdn_commit` 提交所有层的验证记录：

- **缓冲区字段**：
  - `rec_k_all`：`[num_layers, max_bs, k_ver, nk, head_dim]`（`torch.bfloat16`）
  - `rec_v_all`：`[num_layers, max_bs, k_ver, nv, head_dim]`（`torch.bfloat16`）
  - `rec_g_all`：`[num_layers, max_bs, k_ver, nv]`（`torch.float32`）
- **预分配方法**：调用 `ws.ensure_allocated(num_layers=..., min_bs=..., k_ver=..., nk=..., nv=..., head_dim=128, device=...)` 按需分配或在形状、设备匹配且 `max_bs >= min_bs` 时直接复用（分配容量为 `max(min_bs, self.max_bs, 64)`）。
- **ACLGraph 预分配约束**：当当前流处于图捕获阶段（`is_current_stream_capturing() == True`）时，`ensure_allocated(...)` 不会执行新显存分配并返回 `False`。调用方必须在 ACLGraph 捕获**之前**预先调用 `ensure_allocated(...)`，确保 `min_bs` 覆盖最大捕获批大小且 `(num_layers, k_ver, nk, nv, head_dim, device)` 匹配。

## tilelang 后端

- **`Generation.ARCH35`（Ascend 950 / `dav-3510`）**：依赖 `TileLang-Ascend`（`tile-ai/tilelang-ascend`，含 `tilelang/ascend/language/simd.py`）、`bisheng`、`ld.lld` 与 CANN 9.2+（`c_api/asc_simd.h`）。采用 28-AIC + 56-AIV 3 级跨核流水混合核（对 `2 <= k_ver <= 4, 1 <= G <= 4, (G+1)*k_ver <= 16`、BF16 `ssm_states`、无 `conv_bias` 且有 `norm_weight` 走定制打包快路径，其余情形走 O(1)-UB 通用核），具备按核精确迭代数、寄存器常驻 `vnew`、硬件 SFU 除法，以及面向 `ConvState`/`Out`/`RecK`/`RecV`/`RecG` 的 `NORMAL_FV` L2 写策略。
- **`Generation.ARCH22`（Ascend 910B / A2 / A3 / `dav-c220`）**：依赖 `tilelang-mlir-ascend`（`target="npuir"`，含 `tilelang/language/customize_npuir.py`）与 `bishengir-compile`。在独立子进程中编译以避免与 CANN TBE `libtvm.so` 的 TVM PackedFunc 符号冲突，运行时加载缓存的独立 C++ 扩展执行单次持久化 AIV 核（`TILE_V=32` 分块，融合 Conv1D、Q/K L2Norm、GDN 验证递推、可选门控 RMSNorm 及提交记录写出）。
- 两代芯片在 BF16 `ssm_states` 下支持 `1 <= k_ver <= 16`，在 FP32 `ssm_states` 下支持 `1 <= k_ver <= 8`（FP32 且 `k_ver > 8` 时 `auto` 透明回退到 `torch_native`）。

## torch_native 后端

- 独立的 FP32 PyTorch 参考实现，与逐步单 token GDN decode + 门控 RMSNorm 数学等价。

## 调用示例

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.attention.gdn import (
    create_gdn_verify_workspace,
    fused_gdn_commit,
    fused_gdn_verify_rmsnorm,
)

L, S, B, K, NK, NV, D = 2, 16, 4, 4, 16, 48, 128
qkv_dim = (2 * NK + NV) * D
qkvz = torch.randn(B * K, qkv_dim + NV * D, device="npu", dtype=torch.bfloat16) * 0.2
ba = torch.randn(B * K, 2 * NV, device="npu", dtype=torch.bfloat16) * 0.2
conv_w = torch.randn(4, qkv_dim, device="npu", dtype=torch.bfloat16) * 0.2
conv_states = torch.randn(L, S, K + 2, qkv_dim, device="npu", dtype=torch.bfloat16) * 0.2
ssm_states_all = torch.randn(L, S, NV, D, D, device="npu", dtype=torch.bfloat16) * 0.1
A_log = torch.randn(NV, device="npu", dtype=torch.float32) * 0.5 - 1.5
dt_bias = torch.randn(NV, device="npu", dtype=torch.bfloat16) * 0.2
norm_w = torch.ones(D, device="npu", dtype=torch.bfloat16)
cache_indices = torch.arange(B, device="npu", dtype=torch.int32)

# 在 ACLGraph 捕获之外预先分配工作区
ws = create_gdn_verify_workspace()
assert ws.ensure_allocated(
    num_layers=L, min_bs=B, k_ver=K, nk=NK, nv=NV, head_dim=D, device=qkvz.device
)

for layer_idx in range(L):
    out, _, _, _ = fused_gdn_verify_rmsnorm(
        qkvz,
        ba,
        conv_w,
        conv_states[layer_idx],
        A_log,
        dt_bias,
        ssm_states_all[layer_idx],
        cache_indices,
        norm_w,
        batch_size=B,
        k_ver=K,
        num_k_heads=NK,
        num_v_heads=NV,
        workspace=ws,
        linear_layer_idx=layer_idx,
        impl="auto",
    )

last_steps = torch.tensor([0, 1, 2, 3], device="npu", dtype=torch.int32)
fused_gdn_commit(
    ssm_states_all, ws.rec_k_all, ws.rec_v_all, ws.rec_g_all, cache_indices, last_steps
)
```
