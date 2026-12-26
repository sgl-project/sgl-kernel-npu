# multi_router_topk

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 支持 | 支持 |
| `auto` | 支持 | 支持 |
| `torch_native` | 支持 | 支持 |

## 函数原型

`auto` 选择 `triton`。

```python
from sgl_kernel_npu.operators.moe import multi_router_topk


def multi_router_topk(
    logits,
    correction_bias,
    per_expert_scale,
    topk,
    renormalize,
    *,
    num_routers,
    impl="auto",
) -> tuple[torch.Tensor, torch.Tensor]: ...
```

## 功能说明

面向 ERNIE 5.5 Flash Multi-Router Latent MoE 的融合路由算子。`logits` 为多个 Router 拼接后的 Row-Major Router GEMM 输出，形状为 `[T, num_routers * E]`，其中 `T = logits.shape[0]` 为 Token 数，`E = logits.shape[1] / num_routers` 为每个 Router 的专家数，`r` 取值 `[0, num_routers)` 表示 Router 索引，`e` 取值 `[0, E)` 表示专家索引。对每个 Token `t`（`t` 取值 `[0, T)`）：

1. `scores[t, e] = sum_{r=0}^{num_routers - 1} sigmoid(logits[t, r * E + e])`，Sigmoid 与累加均在 FP32 下完成。
2. `biased_scores[t, e] = scores[t, e] + correction_bias[e]`；Correction Bias 仅参与专家选择，不进入最终权重。`±inf` Bias 按正常顺序参与比较：例如 `-inf` 可屏蔽某个专家，`-inf` 之间分数相同时取尚未选中的最小专家 ID。
3. `topk_ids[t]` 取 `biased_scores[t, e]` 最大的 `topk` 个互不重复的专家 `e`，按降序排列；分数相同时较小专家 ID 优先。
4. 对 `k` 取值 `[0, topk)`，`selected[t, k] = scores[t, topk_ids[t, k]]`，必须使用未加 Bias 的原始分数。
5. 当 `renormalize=True` 时，令 `denominator[t] = sum_{k=0}^{topk - 1} selected[t, k]`；若 `denominator[t] != 0`，则 `normalized[t, k] = selected[t, k] / denominator[t]`，否则 `normalized[t, k] = selected[t, k]`（分母为 0 时替换为 `1.0`）。当 `renormalize=False` 时，`normalized[t, k] = selected[t, k]`，不做归一化。
6. `topk_weights[t, k] = normalized[t, k] * per_expert_scale[topk_ids[t, k]]`。

输入不会被修改。NaN 输入不在支持范围内；`+inf` / `-inf` Logits 按 IEEE Sigmoid 语义处理。每个 Router 的专家数 `E` 不得超过 4096；超过时会在启动 Kernel 前抛出 `ValueError`，因为 Triton 后端的片上专家 Tile 会超出 Vector Core 的 Unified Buffer 预算。

## 参数与返回值

所有 Tensor 须位于同一 NPU 设备。`E` 表示每个 Router 的专家数（`logits.shape[1] / num_routers`）。

| 参数 | 类型与形状 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `logits` | FP32 或 BF16 `[tokens, num_routers * E]` | `Required` | Router GEMM 输出；内层 Stride 必须为 1，支持非紧密 Row Stride。BF16 在计算前转 FP32。 |
| `correction_bias` | 连续 FP32 `[E]` | `Required` | 仅用于专家选择的 Bias，每个专家一个值；支持 `±inf` 值并按正常顺序比较。 |
| `per_expert_scale` | 连续 FP32 `[E]` | `Required` | 每个专家一个 Scale，在可选归一化之后乘到权重上。 |
| `topk` | int | `Required` | 每个 Token 选择的专家数，`1 <= topk <= E`；Triton 后端以运行时循环执行 Repeat 选择，因此支持到 `E` 的任意取值。 |
| `renormalize` | bool | `Required` | 是否对选中的原始分数按 Token 归一化为和为 1（分母为 0 时回退为 `1.0`）；为 false 时权重不归一化。 |
| `num_routers` | int | `Required` | Logits 中折叠的 Router 数量，正整数。 |
| `impl` | str | `'auto'` | `auto` 选择 `triton`；也可显式指定 `triton` 或 `torch_native`。 |

| 返回值 | 类型与形状 | 说明 |
| --- | --- | --- |
| `topk_weights` | FP32 `[tokens, topk]` | 选中的原始分数乘以 `per_expert_scale[topk_ids]`；仅当 `renormalize=True` 时归一化为和为 1（分母为 0 时回退为 `1.0`）。 |
| `topk_ids` | INT32 `[tokens, topk]` | 选中的专家 ID，按 Bias 修正后的分数降序排列，相同时较小 ID 优先。 |

`tokens == 0` 时返回对应形状的空 Tensor。非法 Shape、Dtype、`topk` 或 `num_routers` 在启动 Kernel 前抛出 `TypeError` / `ValueError`。

## triton 后端

每个 Program 处理 `BLOCK_T` 个 Token 的 2D Tile：在运行时 Router 循环中累加所有 Router 的 FP32 Sigmoid 并加 Bias，专家 Logits 全程保留在片上。Token 数不超过 16 时取 `BLOCK_T=1`，更大批次取 `BLOCK_T=8`，并在专家或 TopK 输出 Tile 较宽时受片上容量上限约束缩小（按同时在用的 `[BLOCK_T, next_power_of_2(experts)]` 与 `[BLOCK_T, next_power_of_2(topk)]` Tile 占用 Vector Core Unified Buffer 三分之二推导的 2 的幂行数上限；在 `experts=512, topk=10` 时上限保持 `BLOCK_T=8`，`experts=4096, topk=10` 时降为 `1`）。`experts`、`num_routers`、`topk`、`tokens` 与 Row Stride 均为运行时标量 Kernel 参数，只有对齐宽度、`BLOCK_T` 与 `renormalize` 开关是编译期常量，因此不同元数据与 Token 数复用同一份已编译 Kernel。TopK 仅基于带 Bias 的分数 Tile 执行运行时 Repeat 选择循环，代码体积不随 `topk` 增长；索引通过 FP32 掩码归约提取（Ascend 整数归约明显更慢），显式的可用掩码避免在 `-inf` 修正分数层重复选中已选通道，相同分数时较小 ID 优先。选择结束后，选中专家的未加 Bias 原始分数通过片上 Gather 从分数 Tile 中取得（循环内无整行归约，也无全局内存 Gather）；可选归一化、Per-Expert Scale 与写回在同一 Kernel 内完成，不产生中间 `[tokens, experts]` 的 GM 写回。当 `tokens >= 64`、`experts >= 64` 且 `topk >= 4` 时，切换为三阶段路径：Triton 预处理 Kernel 写出 FP32 带 Bias 分数，`torch.argsort(..., descending=True, stable=True)` 按小 ID 优先语义排序，再由 Triton Finalize Kernel 连续读取 Logits 与 Scale 行并在片上通过 `tl.gather` 提取选中专家的原始分数与 Scale（不额外分配未加 Bias 的分数缓冲）。

## torch_native 后端

完全 Tensor 化的独立参考实现：`torch.sigmoid` 求和、加 Bias、`torch.argsort(descending=True, stable=True)` 选择 TopK、Gather 原始分数、可选归一化（分母为 0 时替换为 1）并乘 Scale。稳定排序保证与 Triton 后端一致的小 ID 优先 Tie-Break。

## 调用示例

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.moe import multi_router_topk

tokens, experts, routers, topk = 16, 512, 2, 10
logits = torch.randn(tokens, routers * experts, device="npu")
correction_bias = torch.randn(experts, device="npu") * 0.02
per_expert_scale = torch.rand(experts, device="npu") + 0.5

weights, ids = multi_router_topk(
    logits,
    correction_bias,
    per_expert_scale,
    topk,
    True,
    num_routers=routers,
    impl="triton",
)
print(weights.shape, ids.shape, weights.dtype, ids.dtype)
```
