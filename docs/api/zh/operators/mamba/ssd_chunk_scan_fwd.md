# ssd_chunk_scan_fwd

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 支持 | 支持 |
| `torch_native` | 支持 | 支持 |

## 函数签名

`auto` 选择 `triton`。

```python
from sgl_kernel_npu.operators.mamba import ssd_chunk_scan_fwd


def ssd_chunk_scan_fwd(
    cb, x, dt, dA_cumsum, C, states, D=None, z=None, seq_idx=None,
    chunk_indices=None, chunk_offsets=None, initial_states=None,
    out=None, *, impl="auto",
): ...
```

## 功能说明

将衰减后的前置状态项 `C @ prev_state` 与块内因果和 `Σ(cb[m,k] × exp(dA[m]-dA[k]) × dt[k] × x[k])` 相加。前置状态转为 `C.dtype`，缩放后的 cb 转为 `x.dtype`，矩阵乘以 FP32 累加。按需加 `D × x` 并应用 `SiLU(z)`。

packed 热前缀使用 `seq_idx` 中的请求编号，以及 `chunk_indices` 和 `chunk_offsets`，在请求起点选择对应初态。packed 冷前缀根据 `seq_idx` 屏蔽跨请求状态。普通 batch 使用 state passing 生成的 chunk 入口状态。未传入 `seq_idx` 和 chunk 元数据时，`initial_states` 不参与计算。

## 参数与返回值

张量位于同一设备。`Q = ceil(L/K)`，`G` 整除 `H`。接口按需连续化 x、C、D 和 z 的最内维。

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `cb` | Tensor | 必填 | FP32 C×B 块 `[Bsz, Q, G, K, K]`，packed 模式须先屏蔽跨请求项。 |
| `x` | Tensor | 必填 | 浮点输入 `[Bsz, L, H, P]`。 |
| `dt`、`dA_cumsum` | Tensor | 必填 | FP32 步长及累积衰减 `[Bsz, H, Q, K]`。 |
| `C` | Tensor | 必填 | 浮点系数 `[Bsz, L, G, N]`。 |
| `states` | Tensor | 必填 | 状态传递产生的浮点 chunk 入口状态 `[Bsz, Q, H, P, N]`。 |
| `D` | Tensor | `None` | 浮点跳连系数 `[H]` 或 `[H, P]`。 |
| `z` | Tensor | `None` | 浮点门控，形状同 x。 |
| `seq_idx` | Tensor | `None` | packed 行的整数请求编号 `[Bsz, L]`。packed 热前缀必填。 |
| `chunk_indices`、`chunk_offsets` | Tensor | `None` | 配对的一维整数物理 chunk 编号和偏移。packed 热前缀必填。 |
| `initial_states` | Tensor | `None` | 单 batch packed 热前缀的浮点请求初态 `[R, H, P, N]`。普通 batch 通过 `states` 接收 state passing 生成的 chunk 入口状态。 |
| `out` | Tensor | `None` | 必填的预分配浮点输出，形状同 x。输出须与 x 同设备，视图可写且元素互不重叠。Triton 后端要求最内维 stride 为 1，外层维度允许非连续，也支持带 padding 的视图。 |
| `impl` | str | `"auto"` | 可选 `"auto"`、`"triton"`、`"torch_native"`。 |

| 返回值 | 类型 | 说明 |
| --- | --- | --- |
| result | Tensor 或 `None` | 原地更新 `out`。提供 z 时返回同形状、`x.dtype` 的门控前结果，否则返回 `None`。 |

## triton 后端

Triton wrapper 按需将 pseudo-chunk 编号和偏移转换为连续张量。packed scan 在设备侧读取请求编号和 pseudo-chunk 元数据。

## torch_native 后端

用 PyTorch 逐 chunk 对照衰减、因果掩码、转换和门控。

## 示例

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.mamba import ssd_chunk_scan_fwd

device = "npu"
B, L, H, G, P, N, K = 1, 3, 2, 1, 32, 16, 128
x = torch.ones(B, L, H, P, device=device, dtype=torch.bfloat16)
dt = torch.ones(B, H, 1, K, device=device, dtype=torch.float32)
dA_cumsum = torch.zeros_like(dt)
cb = torch.ones(B, 1, G, K, K, device=device, dtype=torch.float32)
C = torch.ones(B, L, G, N, device=device, dtype=x.dtype)
states = torch.zeros(B, 1, H, P, N, device=device, dtype=torch.float32)
out = torch.empty_like(x)
ssd_chunk_scan_fwd(cb, x, dt, dA_cumsum, C, states, out=out, impl="triton")
```
