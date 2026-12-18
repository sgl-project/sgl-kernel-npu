# hc_combine

## 硬件支持

由于 arch22 系列成员验证方式不同，此处分开列出。A3 指 Ascend910_93 系列，A2 指 Ascend910B 系列。

| 实现 | arch22 A3 | arch22 A2 | arch35 |
| --- | --- | --- | --- |
| `tilelang` | 不支持 | 不支持 | 支持 |
| `triton` | 支持 | 未验证 | 支持 |
| `ascendc` | 支持 | 未验证 | 不支持 |
| `auto` | 支持 | 未验证 | 支持 |
| `torch_native` | 支持 | 未验证 | 支持 |

`auto` 在 `arch35` 且已安装 `tilelang`、`precomputed_gates is None` 并且 `hs` 为 `[64, 8192]` 范围内的 64 倍数时优先选择 `tilelang`，其余情况在 `arch22` 和 `arch35` 上均选择通用 `triton` 路径。
显式指定 `impl="ascendc"` 时采用 BF16 `F.linear` 投影加 arch22 CANN/ACLNN AIV 算子 `hyper_conn_branch_combine`（`SUPPORTED_ARCHS 2201`）；在 arch35 上由注册表直接抛出 `UnsupportedGenerationError`。

## 接口

```python
from typing import Optional
import torch
from sgl_kernel_npu.operators.hyper_conn import hc_combine

def hc_combine(
    block: torch.Tensor,
    residual: torch.Tensor,
    normed: torch.Tensor,
    weight: torch.Tensor,
    hc: int,
    hs: int,
    out: Optional[torch.Tensor] = None,
    *,
    norm_weight: Optional[torch.Tensor] = None,
    norm_eps: float = 1e-6,
    precomputed_gates: Optional[torch.Tensor] = None,
    impl: str = "auto",
):
    ...
```

## 功能说明

根据 `normed` 投影各分支注入门控，将门控后的 `block` 广播叠加到 `residual` 的每个分支，支持任意正整数 `(hc, hs)`：

```text
gate = 2 * sigmoid((normed @ weight.T) / hc)
out[r, c * hs + d] = residual[r, c * hs + d] + gate[r, c] * block[r, d]
```

当提供可选参数 `norm_weight`（`BF16 [hc * hs]`）时，算子会在保留 BF16 combine 结果的基础上直接融合下一层 `hc × hs` Grouped Gemma RMSNorm 并返回 `(output, output_normed)`。当提供可选参数 `precomputed_gates`（`BF16/FP32 [R, hc]`）时跳过门控投影。

所有张量位于同一 NPU，输入不修改；零行返回空输出。

## 参数与返回值

| 参数 | 类型 | 形状 / 数据类型 | 默认值 | 说明 |
| --- | --- | --- | --- | --- |
| `block` | `torch.Tensor` | `[R, hs]`，BF16 | 必填 | NPU 连续输入。 |
| `residual` | `torch.Tensor` | `[R, hc * hs]`，BF16 | 必填 | 同设备连续残差。 |
| `normed` | `torch.Tensor` | `[R, hc * hs]`，BF16 | 必填 | 同设备连续归一化残差。 |
| `weight` | `torch.Tensor` | `[hc, hc * hs]`，BF16 | 必填 | 同设备连续注入权重。 |
| `hc` | `int` | — | 必填 | 正整数（`ascendc` 要求 `[1, 8]` 内 2 的幂）。 |
| `hs` | `int` | — | 必填 | 正整数（`ascendc` 要求 `[16, 4096]` 内 16 的倍数）。 |
| `out` | `torch.Tensor` 或 `None` | `[R, hc * hs]`，BF16 | `None` | 可选连续预分配输出，不可与任何输入别名或重叠，且不能与 `norm_weight` 同时使用。 |
| `norm_weight` | `torch.Tensor` 或 `None` | `[hc * hs]`，BF16 | `None` | 仅关键字可选参数：`block.device` 上的连续权重，用于融合下一层 Grouped Gemma RMSNorm。 |
| `norm_eps` | `float` | — | `1e-6` | 仅关键字参数：提供 `norm_weight` 时使用的有限正 epsilon。 |
| `precomputed_gates` | `torch.Tensor` 或 `None` | `[R, hc]`，BF16/FP32 | `None` | 仅关键字可选参数：预计算门控 logits（仅 `triton` / `torch_native` 支持）。 |
| `impl` | `str` | — | `"auto"` | 仅关键字：`auto`、`tilelang`、`triton`、`ascendc`、`torch_native`。 |

| 返回值 | 类型 | 形状 | 数据类型 | 说明 |
| --- | --- | --- | --- | --- |
| `output` | `torch.Tensor` \| `tuple[torch.Tensor, torch.Tensor]` | `[R, hc * hs]`（或一对） | `torch.bfloat16` | 合并结果；提供 `out` 时原位写入并返回 `out`；提供 `norm_weight` 时返回 `(output, output_normed)`。 |

## tilelang 后端

在 `arch35` 且安装 TileLang-Ascend（CANN 9.2+）时可用，要求 `precomputed_gates is None` 且 `hs` 为 `[64, 8192]` 内的 64 倍数。将 FP32 门控点积、门控残差融合与可选下层 Grouped Gemma RMSNorm 融合进单个 AIV SimdVF 核。显式指定 `impl="tilelang"` 时对不支持的形状抛出 `ValueError`。

## triton 后端

使用 FP32 计算门控投影（split-K / full-row Triton 核或可选 `precomputed_gates`）、门控残差加法以及可选下层 Grouped Gemma RMSNorm，最终写为 BF16。启动前检查输入元数据，支持任意正整数 `(hc, hs)`、`out`、graph capture 以及原地更新输入后的 replay。

## ascendc 后端

`F.linear` 投影以 BF16 执行，`torch.ops.npu.hyper_conn_branch_combine` 内部以 FP32 计算并在写回 `out` 时舍入为 BF16。支持 `[1, 8]` 内 2 的幂次 `hc`、`[16, 4096]` 内 16 倍数 `hs` 以及零拷贝预分配 `out`。

## torch_native 后端

独立 CPU FP64 精度参考实现。

## 示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.hyper_conn import hc_combine

residual = torch.randn(32, 8192, device="npu", dtype=torch.bfloat16)
block = torch.randn(32, 2048, device="npu", dtype=torch.bfloat16)
weight = torch.zeros(4, 8192, device="npu", dtype=torch.bfloat16)
y_auto = hc_combine(block, residual, residual, weight, 4, 2048)
y_ascendc = hc_combine(block, residual, residual, weight, 4, 2048, impl="ascendc")
```
