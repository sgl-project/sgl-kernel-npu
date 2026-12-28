# grouped_gemma_rmsnorm

## 硬件支持

由于 arch22 系列成员验证方式不同，此处分开列出。A3 指 Ascend910_93 系列，A2 指 Ascend910B 系列。

| 实现 | arch22 A3 | arch22 A2 | arch35 |
| --- | --- | --- | --- |
| `tilelang` | 不支持 | 不支持 | 支持 |
| `triton` | 支持 | 未验证 | 支持 |
| `ascendc` | 支持 | 未验证 | 不支持 |
| `auto` | 支持 | 未验证 | 支持 |
| `torch_native` | 支持 | 未验证 | 支持 |

`auto` 在 `arch35` 且已安装 `tilelang`、`out is None`、`x` 为 2-D 且 `weight.numel() == x.shape[1]`、并且 `group_size` 为 `[64, 16384]` 范围内的 64 倍数时优先选择 `tilelang`，其余情况在 `arch22` 和 `arch35` 上均选择通用单遍 `triton` 后端。显式指定 `impl="ascendc"` 时调用 arch22 CANN/ACLNN 算子 `hyper_conn_grouped_norm`（`SUPPORTED_ARCHS 2201`，覆盖 `ascend910b` 与 `ascend910_93`）；在 arch35 上由注册表直接抛出 `UnsupportedGenerationError`。A2 因无硬件 CI 覆盖标注为“未验证”。

## 接口

```python
from typing import Optional
import torch
from sgl_kernel_npu.operators.norm import grouped_gemma_rmsnorm

def grouped_gemma_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    group_size: Optional[int] = None,
    eps: float = 1e-6,
    out: Optional[torch.Tensor] = None,
    *,
    impl: str = "auto",
) -> torch.Tensor:
    ...
```

同模块保留 `can_use_grouped_gemma_rmsnorm(x, weight, group_size)` 用于检查 `4x2048` 和 `4x2560` 两种融合形状。

## 功能说明

沿最后一维按固定组宽 `group_size` 做独立 RMSNorm，并在 float32 下乘以 `1 + weight`，最终写回时舍入为 BF16：

```text
inv    = rsqrt(mean(x_g^2) + eps)
out[g, d] = bf16((x_g[d] * inv) * (1 + weight[(g * group_size + d) % weight.numel()]))
```

其中 `g` 为组索引，`d` 为组内列索引（`0 <= d < group_size`）。

`triton` 支持任意整除 `x.shape[-1]` 的正整数 `group_size`、共享或分 branch 循环权重、`>= 2-D` 连续输入以及预分配 `out`。`ascendc` 支持 8 的倍数且不超过 4096 的通用组宽、共享或分 branch 循环权重、2-D/3-D 连续输入以及零拷贝预分配 `out`。

## 参数与返回值

| 参数 | 类型 | 形状 / 数据类型 | 默认值 | 说明 |
| --- | --- | --- | --- | --- |
| `x` | `torch.Tensor` | `[..., N]`，BF16 | 必填 | NPU 连续张量（`ndim >= 2`），`N` 需整除 `group_size`。 |
| `weight` | `torch.Tensor` | `[W]`，BF16 | 必填 | 与 `x` 同设备的 1-D 连续张量，`W` 为 `group_size` 正整数倍且周期整除总组数。 |
| `group_size` | `int` 或 `None` | — | `None` | 整除 `N` 的正整数（`None` 取 `x.shape[-1]`）；`ascendc` 要求 `[8, 4096]` 内 8 的倍数。 |
| `eps` | `float` | — | `1e-6` | 正有限 float32 稳定项。 |
| `out` | `torch.Tensor` 或 `None` | `x.shape`，BF16 | `None` | 可选连续预分配输出，不可与 `x` 或 `weight` 别名或重叠。 |
| `impl` | `str` | — | `"auto"` | 仅关键字：`auto`、`tilelang`、`triton`、`ascendc`、`torch_native`。 |

| 返回值 | 类型 | 形状 | 数据类型 | 说明 |
| --- | --- | --- | --- | --- |
| `output` | `torch.Tensor` | `x.shape` | `torch.bfloat16` | 归一化结果；提供 `out` 时原位写入并返回 `out`。 |

## tilelang 后端

在 `arch35` 且安装 TileLang-Ascend（CANN 9.2+）时可用，要求 `x`/`weight` 连续 BF16（`x` 为 2-D 且 `weight.shape == (x.shape[1],)`）且 `group_size` 为 `[64, 16384]` 内的 64 倍数，走单遍 AIV SimdVF 核。显式指定 `impl="tilelang"` 时对不支持的形状抛出 `ValueError`。

## triton 后端

启动前检查输入元数据，使用单遍融合 Triton 核（`group_size > 4096` 时走分块路径）在线读取 BF16 权重并加 1。支持任意正整数 `(G, D)`、循环权重、`>= 2-D` 输入、预分配 `out`、graph capture 以及原地更新输入后的 replay。

## ascendc 后端

显式 arch22 CANN/ACLNN AIV 后端（`torch.ops.npu.hyper_conn_grouped_norm`），支持通用组宽与零拷贝 `out`，支持 NPUGraph。

## torch_native 后端

独立 CPU FP64 精度参考实现。

## 示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.norm import grouped_gemma_rmsnorm

x = torch.randn(32, 8192, device="npu", dtype=torch.bfloat16)
weight = torch.zeros(8192, device="npu", dtype=torch.bfloat16)
y_auto = grouped_gemma_rmsnorm(x, weight, 2048, 1e-6)
y_ascendc = grouped_gemma_rmsnorm(x, weight, 2048, 1e-6, impl="ascendc")
```
