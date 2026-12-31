# ssd_chunk_state_fwd

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 支持 | 支持 |
| `torch_native` | 支持 | 支持 |

## 函数签名

`auto` 选择 `triton`。

```python
from sgl_kernel_npu.operators.mamba import ssd_chunk_state_fwd


def ssd_chunk_state_fwd(
    B, x, dt, dA_cumsum, seq_idx=None, states=None, states_in_fp32=True, *, impl="auto"
): ...
```

## 功能说明

计算每个物理 chunk 的 SSM 状态贡献。以 `exp(dA_last - dA_token) × dt_token` 缩放 B，转为 `x.dtype` 后与 x 做矩阵乘并用 FP32 累加。提供 `seq_idx` 时，仅保留与 chunk 末尾 token 同请求的贡献。尾块的累积衰减沿用 cumsum 阶段的末值填充。

## 参数与返回值

张量位于同一设备。`Q = ceil(L/K)`，`G` 整除 `H`。接口按需连续化 x 和 B 的最内维。

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `B` | Tensor | 必填 | 浮点系数 `[Bsz, L, G, N]`。 |
| `x` | Tensor | 必填 | 浮点输入 `[Bsz, L, H, P]`。已验证 BF16。 |
| `dt`、`dA_cumsum` | Tensor | 必填 | FP32 步长与 chunk 内累积衰减 `[Bsz, H, Q, K]`。 |
| `seq_idx` | Tensor | `None` | 整数请求编号 `[Bsz, L]`。 |
| `states` | Tensor | `None` | 可写 FP16、BF16 或 FP32 输出 `[Bsz, Q, H, P, N]`，设备与 `x` 相同。Triton 后端要求最内维 stride 为 1，外层维度允许非连续。 |
| `states_in_fp32` | bool | `True` | 仅在分配输出时生效，`False` 使用 `B.dtype`。 |
| `impl` | str | `"auto"` | 可选 `"auto"`、`"triton"`、`"torch_native"`。 |

| 返回值 | 类型 | 说明 |
| --- | --- | --- |
| result | Tensor | 形状 `[Bsz, Q, H, P, N]`。提供 `states` 时返回该张量。 |

## triton 后端

在 NPU 上融合缩放、请求掩码和矩阵乘。根据输入形状选择 tile，每维最多 128 个元素。

## torch_native 后端

用 PyTorch 逐 chunk 计算，保留操作数转换和累加精度。

## 示例

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.mamba import ssd_chunk_state_fwd

device = "npu"
B, L, H, G, P, N, K = 1, 3, 2, 1, 32, 16, 128
x = torch.ones(B, L, H, P, device=device, dtype=torch.bfloat16)
dt = torch.ones(B, H, 1, K, device=device, dtype=torch.float32)
dA_cumsum = torch.zeros_like(dt)
coeff = torch.ones(B, L, G, N, device=device, dtype=x.dtype)
states = ssd_chunk_state_fwd(coeff, x, dt, dA_cumsum, impl="triton")
```
