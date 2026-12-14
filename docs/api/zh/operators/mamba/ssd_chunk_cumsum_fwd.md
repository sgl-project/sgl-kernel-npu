# ssd_chunk_cumsum_fwd

变换逐 token 的步长，并计算 Mamba2 SSD 所需的累计状态衰减。

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 支持 | 支持 |
| `torch_native` | 支持 | 支持 |

## 函数签名

```python
from sgl_kernel_npu.operators.mamba import ssd_chunk_cumsum_fwd


def ssd_chunk_cumsum_fwd(
    dt,
    A,
    chunk_size,
    dt_bias=None,
    dt_softplus=False,
    dt_limit=(0.0, float("inf")),
    *,
    impl="auto",
): ...
```

`auto` 选择 Triton。

## 功能说明

在 FP32 中计算 `u = clamp(softplus(dt + dt_bias), lo, hi)`，仅在启用时应用 softplus。按 head 和物理 chunk 对 `A * u` 求前缀和。尾块补齐位置的 `u` 为零，累计值保持为最后一个有效 token 的结果。

## 参数

张量位于同一 NPU 设备。支持普通 strided 布局。

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `dt` | 浮点 Tensor | 必填 | `[B, L, H]` 逐 token 步长 |
| `A` | 浮点 Tensor | 必填 | `[H]` 状态衰减系数 |
| `chunk_size` | int | 必填 | chunk 长度 `K`，必须为正数。Triton（含 `auto`）要求 `K <= 512`。支持 96 等非二次幂长度。 |
| `dt_bias` | 浮点 Tensor | `None` | `[H]`，在 softplus 前加到步长上 |
| `dt_softplus` | bool | `False` | 启用阈值为 20 的 FP32 softplus |
| `dt_limit` | 浮点数二元组 | `(0.0, +inf)` | 裁剪上下限 |
| `impl` | str | `auto` | `auto`、`triton` 或 `torch_native` |

## 返回值

| 返回值 | 形状与类型 | 说明 |
| --- | --- | --- |
| `dA_cumsum` | `[B, H, C, K]` FP32 | 累计衰减 |
| `dt_out` | `[B, H, C, K]` FP32 | 变换后的步长 |

## Triton 后端

token tile 向上取二次幂，写入时按逻辑 chunk 长度掩码。

## Torch-native 后端

在输入设备上用 PyTorch 实现 softplus、补齐和前缀和。

## 示例

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.mamba import ssd_chunk_cumsum_fwd

dt = torch.ones(1, 129, 4, device="npu", dtype=torch.bfloat16)
A = -torch.ones(4, device="npu", dtype=torch.float32)
dA, dt_out = ssd_chunk_cumsum_fwd(dt, A, 128, dt_softplus=True, impl="triton")
```
