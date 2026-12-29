# fused_gdn_commit

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `tilelang` | 支持 | 支持 |
| `torch_native` | 支持 | 支持 |

## 函数原型

默认选项为 `auto`，在 `Generation.ARCH35`（`TileLang-Ascend`）与 `Generation.ARCH22`（`tilelang-mlir-ascend` / NPUIR）上当对应后端可用时优先选择 `tilelang`（可通过 `SGL_NPU_DISABLE_TILELANG=1`、`SGL_NPU_DISABLE_FUSED_GDN_COMMIT_TILELANG=1` 或 `SGL_NPU_DISABLE_FUSED_GDN_VERIFY_TILELANG=1` 关闭），否则透明回退到 `torch_native`。

```python
from sgl_kernel_npu.operators.attention.gdn import fused_gdn_commit


def fused_gdn_commit(
    ssm_states_all,
    rec_k_all,
    rec_v_all,
    rec_g_all,
    dst_slots,
    last_steps,
    *,
    track_slots=None,
    track_steps=None,
    impl="auto",
): ...
```

## 功能说明

在 Ascend 950（`arch35`）与 Ascend 910B/A2/A3（`arch22`）上通过单次持久化核启动，跨所有线性注意力层原地提交投机解码接受后的 SSM 状态：
$$S_{\text{last}} = \exp(G_{\text{last}}) \cdot S_0 + \sum_{t=0}^{\text{last}} \exp(G_{\text{last}} - G_t)\, v_t k_t^\top$$
当同时传入 `track_slots` 与 `track_steps` 时，在覆盖 `dst_slots[b]` 之前直接基于初态 $S_0$ 计算并写出 Radix Cache 页边界检查点 $S_{\text{track}}$ 到 `ssm_states_all[:, track_slots[b]]`。

无效槽位处理规则（跳过语义在 `arch35`/`arch22` 的 `tilelang` 与 `torch_native` 之间保持一致；但无 host-device 同步（ACLGraph 安全）仅适用于 `arch35`/`arch22` 的 `tilelang` 后端，`torch_native` 使用 `.tolist()` 将索引传回 host，不具备 ACLGraph 安全性）：
- 若 `dst_slots[b] < 0` 或 `dst_slots[b] >= num_slots`，或 `last_steps[b] < 0` 或 `last_steps[b] >= K_VER`，则完全跳过请求 `b`（包含该请求的检查点写出），不影响状态池中任何槽位。
- 若 `dst_slots[b]` 与 `last_steps[b]` 有效，但 `track_slots[b] < 0`、`track_slots[b] >= num_slots`、`track_steps[b] < 0` 或 `track_steps[b] >= K_VER`，则仅跳过检查点写出，正常提交 `dst_slots[b]`。

## 参数与返回值

| 参数 | 类型 | Shape | Dtype | 默认值 | 描述与约束 |
| --- | --- | --- | --- | --- | --- |
| `ssm_states_all` | `torch.Tensor` | `[L, num_slots, NV, 128, 128]` | `torch.bfloat16`、`torch.float32` | 必填 | 全层 SSM 状态池，原地更新。 |
| `rec_k_all` | `torch.Tensor` | `[L, max_bs, K_VER, NK, 128]` | `torch.bfloat16` | 必填 | 验证阶段产出的归一化 K 记录。 |
| `rec_v_all` | `torch.Tensor` | `[L, max_bs, K_VER, NV, 128]` | `torch.bfloat16` | 必填 | 验证阶段产出的 WY 创新向量记录。 |
| `rec_g_all` | `torch.Tensor` | `[L, max_bs, K_VER, NV]` | `torch.float32` | 必填 | 验证阶段产出的累积对数衰减记录。 |
| `dst_slots` | `torch.Tensor` | `[B]` | 整型 | 必填 | 目标状态槽位索引，有效范围为 `[0, num_slots - 1]`（`< 0` 或 `>= num_slots` 跳过该请求）。 |
| `last_steps` | `torch.Tensor` | `[B]` | 整型 | 必填 | 每条请求的接受步索引，有效范围为 `[0, K_VER - 1]`（`< 0` 或 `>= K_VER` 跳过该请求）。 |
| `track_slots` | `torch.Tensor` 或 `None` | `[B]` | 整型 | `None` | 可选的 Radix 检查点槽位，有效范围为 `[0, num_slots - 1]`（`< 0` 或 `>= num_slots` 跳过检查点写出）。 |
| `track_steps` | `torch.Tensor` 或 `None` | `[B]` | 整型 | `None` | 可选的 Radix 检查点步索引，有效范围为 `[0, K_VER - 1]`（`< 0` 或 `>= K_VER` 跳过检查点写出）。 |
| `impl` | `str` | — | — | `"auto"` | 仅限关键字参数；可选 `"auto"`、`"tilelang"`（`ARCH22` 与 `ARCH35`）或 `"torch_native"`。 |

| 返回值 | 类型 | Shape | Dtype | 描述与约束 |
| --- | --- | --- | --- | --- |
| `result` | `torch.Tensor` | `[L, num_slots, NV, 128, 128]` | 同 `ssm_states_all` | 原地更新后的 `ssm_states_all` 别名。 |

## tilelang 后端

- **`Generation.ARCH35`（Ascend 950 / `dav-3510`）**：依赖 `TileLang-Ascend`（`tile-ai/tilelang-ascend`，含 `tilelang/ascend/language/simd.py`）、`bisheng`、`ld.lld` 与 CANN 9.2+（`c_api/asc_simd.h`）。支持 `1 <= K_VER <= 16`、`1 <= GQA <= 8` 及 BF16/FP32 `ssm_states_all`：
  - `1 <= K_VER <= 8`：56-AIV 跨全部 `L * B * NV` 头展平连续 2 级软件流水线（`MTE2 || SimdVF || MTE3`），结合寄存器常驻 K、纯向量衰减掩码、双行展开 FP32 外积累加与流式 L2 访存控制（`NOTALLOC_KEEP` / `NOTALLOC_CI`）。
  - `9 <= K_VER <= 16`：28-AIC + 56-AIV 三核协同 Cube 加速混合核，在 AIC 上完成 `V_dec^T @ K`（`[128, 16] @ [16, 128]`）并在双 AIV（各 64 行）上融合计算 `exp(g_last) * S_0 + dS` 与流式写出。
- **`Generation.ARCH22`（Ascend 910B / A2 / A3 / `dav-c220`）**：依赖 `tilelang-mlir-ascend`（`target="npuir"`，含 `tilelang/language/customize_npuir.py`）与 `bishengir-compile`。在独立子进程中编译以避免与 CANN TBE `libtvm.so` 的 TVM PackedFunc 符号冲突，运行时直接加载缓存的独立 C++ 扩展执行单次持久化 AIV 核（`TILE_V=32` 分块、外提每步 K/V/G 加载与指数衰减、支持 BF16/FP32 `ssm_states_all` 与可选 Radix 检查点）。
- 两代芯片均在设备端无 host-device 同步地完成全部槽位与步索引边界检查（ACLGraph 安全）：对非 `int32` 索引张量（如 `torch.int64`）在窄化为 `int32` 前先在设备端校验范围以避免回绕越界，同时在核内对槽位与步索引执行上下界检查（`0 <= slot < num_slots`、`0 <= step < K_VER`）。

## torch_native 后端

- 独立的 FP32 PyTorch 矩阵求和参考实现，原地更新 `ssm_states_all` 与可选检查点槽位。该后端通过 `.tolist()` 将 `dst_slots`、`last_steps`、`track_slots` 和 `track_steps` 传回 host 检查，与 `tilelang` 具有一致的无效槽位跳过语义，但存在 host-device 同步，不适用于 ACLGraph。

## 调用示例

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.attention.gdn import fused_gdn_commit

L, S, B, K, NK, NV, D = 4, 16, 4, 4, 16, 48, 128
ssm_all = torch.randn(L, S, NV, D, D, device="npu", dtype=torch.bfloat16) * 0.1
rec_k = torch.randn(L, B, K, NK, D, device="npu", dtype=torch.bfloat16) * 0.1
rec_v = torch.randn(L, B, K, NV, D, device="npu", dtype=torch.bfloat16) * 0.1
rec_g = -torch.cumsum(torch.rand(L, B, K, NV, device="npu", dtype=torch.float32) * 0.1, dim=2)
dst_slots = torch.arange(B, device="npu", dtype=torch.int64)
last_steps = torch.tensor([0, 1, 2, 3], device="npu", dtype=torch.int64)

fused_gdn_commit(ssm_all, rec_k, rec_v, rec_g, dst_slots, last_steps, impl="auto")
```
