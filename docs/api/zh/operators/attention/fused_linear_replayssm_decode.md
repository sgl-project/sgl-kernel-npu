# fused_linear_replayssm_decode

## 硬件支持

| 实现 | arch 2201 | arch 3510 |
| --- | --- | --- |
| `ascendc` | 支持 | 支持 |
| `triton` | 支持 | 支持 |
| `torch_native` | 支持 | 支持 |

在 arch 2201 和 arch 3510 上，`auto` 在输入 dtype、shape、stride 与 `L` 满足 Ascend C 约束时选择 `ascendc`（否则自动回退到 `triton`）。

## 函数签名

```python
from sgl_kernel_npu.operators.attention import fused_linear_replayssm_decode

def fused_linear_replayssm_decode(
    mixed_qkv,
    a,
    b,
    A_log,
    dt_bias,
    scale,
    initial_state,
    d_cache,
    k_cache,
    g_cache,
    out,
    ssm_state_indices,
    write_pos,
    force_flush=None,
    use_qk_l2norm_in_kernel=False,
    is_kda=False,
    lower_bound=None,
    *,
    impl="auto",
):
    ...
```

## 功能说明

面向 ReplaySSM Part A 的带环形缓冲区仅输出线性注意力自回归解码算子（每序列 `T = 1` 个 token）。通过 `is_kda` 支持标量门控 Gated DeltaNet（`is_kda=False`）与逐 K 通道门控 Kimi Delta Attention（`is_kda=True`），环形缓冲区长度为 `L`。

对于有效行（物理槽位 `s = ssm_state_indices[n] >= 0`、写游标 `m = write_pos[n]`），Q/K 头索引为 `h = hv // (HV // H)`：

```text
q = scale * q_raw / sqrt(sum(q_raw^2) + 1e-6)   # use_qk_l2norm_in_kernel=True 时
k = k_raw / sqrt(sum(k_raw^2) + 1e-6)           # use_qk_l2norm_in_kernel=True 时
beta = float(cast_to_b_dtype(sigmoid(b)))
g_cur = -exp(A_log) * softplus(a + dt_bias, beta=1, threshold=20)
        # KDA 且 lower_bound != None 时: lower_bound * sigmoid(exp(A_log) * (a + dt_bias))
alpha_cur = exp(g_cur)
```

基于已提交环形记录 `j = 0 .. min(m, L) - 1` 重构当前状态并计算输出：

```text
A = exp(sum_j g_j)
W_j = exp(sum_{i>j} g_i)
S = S_0 * diag(A * alpha_cur) + sum_j d_j (W_j * alpha_cur * k_j)^T
d_cur = beta * (v - S @ k)
out = S @ q + d_cur * (k^T q)
```

- 当 `m >= L - 1` 或 `force_flush[n] != 0`（flush 步）时，将环形缓冲区与当前 token 原地折入 `initial_state[s]`：`S_new = S + d_cur k^T`。
- 否则（非 flush 步），保持 `initial_state[s]` 不变，并在 `0 <= m < L` 时将 `(d_cur, k, g_cur)` 追加写入槽位 `s` 的位置 `m`。
- `ssm_state_indices[n] < 0` 的 padding 行将 `out[n, 0]` 置零，不修改状态或环形缓冲区。

## 参数与返回值

| 参数 | 类型 | 形状 | 数据类型 | 默认值 | 说明与约束 |
| --- | --- | --- | --- | --- | --- |
| `mixed_qkv` | `torch.Tensor` | `[B, 2*H*K + HV*V]` | `bfloat16`（`ascendc`）；浮点（`triton`、`torch_native`） | 必填 | conv1d 后打包的 Q、K、V。 |
| `a` | `torch.Tensor` | `[B, HV]`（GDN）或 `[B, HV, K]` / `[B, HV*K]`（KDA） | 与 `mixed_qkv` 相同 | 必填 | 门控输入。 |
| `b` | `torch.Tensor` | `[B, HV]` | 与 `mixed_qkv` 相同 | 必填 | sigmoid 前的 beta logits。 |
| `A_log` | `torch.Tensor` | `[HV]` | `float32` | 必填 | 每个 value head 的对数衰减缩放参数。 |
| `dt_bias` | `torch.Tensor` | `[HV]`（GDN）或 `[HV, K]` / `[HV*K]`（KDA） | `float32` 或 `bfloat16`（`ascendc`）；浮点（`triton`、`torch_native`） | 必填 | 门控偏置。 |
| `scale` | `float` | — | — | 必填 | query 缩放因子。 |
| `initial_state` | `torch.Tensor` | `[num_slots, HV, V, K]` | `float32` 或 `bfloat16` | 必填 | 状态池，flush 步原地更新；内层三维 `[HV, V, K]` 必须连续。 |
| `d_cache` | `torch.Tensor` | `[num_slots, HV, L, V]` | `float32` 或 `bfloat16` | 必填 | 修正 delta 环形缓冲区，非 flush 步原地更新。 |
| `k_cache` | `torch.Tensor` | `[num_slots, H, L, K]` | 与 `d_cache` 相同 | 必填 | key 环形缓冲区，非 flush 步原地更新。 |
| `g_cache` | `torch.Tensor` | `[num_slots, HV, L]`（GDN）或 `[num_slots, HV, L, K]`（KDA） | `float32` | 必填 | 对数衰减门控环形缓冲区，非 flush 步原地更新。 |
| `out` | `torch.Tensor` | `[B, 1, HV, V]` | 与 `mixed_qkv` 相同 | 必填 | 连续输出缓冲，原地写入。 |
| `ssm_state_indices` | `torch.Tensor` | `[B]` | `int32`（`ascendc`）；`int32` 或 `int64`（`triton`、`torch_native`） | 必填 | 每行的物理状态槽位索引。 |
| `write_pos` | `torch.Tensor` | `[B]` | `int32` | 必填 | 每行的环形缓冲区写游标。 |
| `force_flush` | `torch.Tensor` 或 `None` | `[B]` | `int32` | `None` | 可选的强制 flush 掩码，非零时强制回写 `initial_state`。 |
| `use_qk_l2norm_in_kernel` | `bool` | — | — | `False` | 是否在核内对 Q、K 执行 L2 归一化。 |
| `is_kda` | `bool` | — | — | `False` | `False` 表示 GDN 标量门控，`True` 表示 KDA 逐 K 门控。 |
| `lower_bound` | `float` or `None` | — | — | `None` | KDA 安全门控下界，仅在 `is_kda=True` 时允许设置。 |
| `impl` | `str` | — | — | `"auto"` | 仅关键字参数；支持 `"auto"`、`"ascendc"`、`"triton"`、`"torch_native"`。 |

| 返回值 | 类型 | 形状 | 数据类型 | 说明 |
| --- | --- | --- | --- | --- |
| `(out, initial_state)` | `tuple[torch.Tensor, torch.Tensor]` | `[B, 1, HV, V]`、`[num_slots, HV, V, K]` | 与输入相同 | 原地更新后的输出与状态池引用。 |

## ascendc 后端

- 支持 arch 2201 和 arch 3510（`SglFusedLinearReplayssmDecode`，满足下方约束时由 `auto` 自动选中）。
- 要求 `mixed_qkv`、`a`、`b`、`out` 为 `bfloat16`，`A_log`、`g_cache` 为 `float32`，`dt_bias` 为 `float32` 或 `bfloat16`，`initial_state`、`d_cache`、`k_cache` 为 `float32` 或 `bfloat16` 且 `d_cache`/`k_cache` dtype 一致（`bfloat16` `initial_state` 要求 `bfloat16` ring）。
- 要求 `H > 0`、`0 < HV <= 256`、`HV % H == 0`、`K in {64, 128}`、`1 <= V <= 128`、`1 <= L <= 32`，所有输入同设备且形状一致；原地更新缓冲（`d_cache`/`k_cache`/`g_cache`/`out`）必须连续，`initial_state` 内层三维 `[HV, V, K]` 必须连续且 `stride(0) >= HV * V * K`。只读输入在非连续时会自动转为连续。
- 在 arch 2201 上，大 batch BF16 状态 GDN（`B * HV > 2 * num_aiv`）使用 AIC/AIV 混合 Cube+Vector kernel，小 batch BF16 状态 GDN、FP32 状态 GDN 与 KDA 使用纯 AIV Vector kernel；在 arch 3510 上，所有路径均使用纯 AIV Regbase kernel。

## triton 后端

- 面向昇腾 NPU 的纯 Vector 1D 持久化 Triton kernel。
- 支持 `float16`、`bfloat16`、`float32` 输入、状态与环形缓冲区，支持满足 `NK = 1` 的任意 `K`（如 `K = 96`），并通过流式回退循环支持 `L > 32`。
- 当 `1 < L <= 32` 时使用二维批量加载路径，`BV = min(next_power_of_2(V), 64)`。

## torch_native 后端

- 基于 PyTorch 的独立 FP32 参考实现，支持 GDN/KDA、可选 `lower_bound`、负数 padding 槽位与任意 `L`。

## 示例

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.attention import fused_linear_replayssm_decode

B, H, HV, K, V, L = 4, 4, 8, 128, 128, 16
device, dtype = "npu", torch.bfloat16
mixed_qkv = torch.randn(B, 2 * H * K + HV * V, device=device, dtype=dtype)
a = torch.randn(B, HV, device=device, dtype=dtype) * 0.5
b = torch.randn(B, HV, device=device, dtype=dtype)
A_log = torch.randn(HV, device=device, dtype=torch.float32) * 0.2
dt_bias = torch.randn(HV, device=device, dtype=torch.float32) * 0.1
state = torch.zeros(B, HV, V, K, device=device, dtype=dtype)
d_cache = torch.zeros(B, HV, L, V, device=device, dtype=dtype)
k_cache = torch.zeros(B, H, L, K, device=device, dtype=dtype)
g_cache = torch.zeros(B, HV, L, device=device, dtype=torch.float32)
out = torch.empty(B, 1, HV, V, device=device, dtype=dtype)
indices = torch.arange(B, device=device, dtype=torch.int32)
write_pos = torch.zeros(B, device=device, dtype=torch.int32)

out, state = fused_linear_replayssm_decode(
    mixed_qkv,
    a,
    b,
    A_log,
    dt_bias,
    K**-0.5,
    state,
    d_cache,
    k_cache,
    g_cache,
    out,
    indices,
    write_pos,
    use_qk_l2norm_in_kernel=True,
    impl="auto",
)
print(out.shape)  # torch.Size([4, 1, 8, 128])
```
