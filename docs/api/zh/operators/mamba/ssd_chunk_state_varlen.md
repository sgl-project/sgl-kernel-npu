# ssd_chunk_state_varlen

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 支持 | 支持 |
| `torch_native` | 支持 | 支持 |

## 函数签名

`auto` 选择 `triton`。

```python
from sgl_kernel_npu.operators.mamba import ssd_chunk_state_varlen


def ssd_chunk_state_varlen(
    B, x, dt, dA_cumsum, cu_seqlens, chunk_states, initial_states=None, *, impl="auto"
): ...
```

## 功能说明

对每个 `[start, end)` 区间重建终态。计算尾 chunk 的 `xᵀ @ (B × decay × dt)` 并加衰减后的边界状态。跨 chunk 时使用尾 chunk 入口状态，区间位于尾 chunk 内时使用可选的请求初态。缩放的 B 转为 `x.dtype`，矩阵乘以 FP32 累加。空区间和反向区间输出零状态，其他区间边界必须有效。

## 参数与返回值

张量位于同一设备。token 已 packed 且省略 batch 维，`G` 整除 `H`。接口按需连续化 x 和 B 的最内维。跟踪点可以交错展开起止对，再从结果取 `[::2]`。

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `B` | Tensor | 必填 | 浮点系数 `[L, G, N]`。 |
| `x` | Tensor | 必填 | 浮点输入 `[L, H, P]`。 |
| `dt`、`dA_cumsum` | Tensor | 必填 | FP32 步长及累积衰减 `[H, Q, K]`。 |
| `cu_seqlens` | Tensor | 必填 | 整数区间边界 `[R+1]`。 |
| `chunk_states` | Tensor | 必填 | 浮点 chunk 入口状态 `[Q, H, P, N]`。 |
| `initial_states` | Tensor | `None` | 浮点区间初态 `[R, H, P, N]`，可与 chunk_states 使用不同 dtype。 |
| `impl` | str | `"auto"` | 可选 `"auto"`、`"triton"`、`"torch_native"`。 |

| 返回值 | 类型 | 说明 |
| --- | --- | --- |
| result | Tensor | 新分配的终态 `[R, H, P, N]`，沿用 chunk_states 的 dtype。 |

## triton 后端

在 NPU 上校验区间边界，融合缩放、矩阵乘和边界状态累加。

## torch_native 后端

用 PyTorch 对照尾 chunk 贡献，将区间边界读到主机。

## 示例

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.mamba import ssd_chunk_state_varlen

device = "npu"
B, L, H, G, P, N, K = 1, 3, 2, 1, 32, 16, 128
x = torch.ones(B, L, H, P, device=device, dtype=torch.bfloat16)
dt = torch.ones(B, H, 1, K, device=device, dtype=torch.float32)
dA_cumsum = torch.zeros_like(dt)
coeff = torch.ones(L, G, N, device=device, dtype=x.dtype)
cu = torch.tensor([0, L], device=device, dtype=torch.int32)
chunk_states = torch.zeros(1, H, P, N, device=device, dtype=torch.float32)
states = ssd_chunk_state_varlen(
    coeff, x[0], dt[0], dA_cumsum[0], cu, chunk_states, impl="triton"
)
```
