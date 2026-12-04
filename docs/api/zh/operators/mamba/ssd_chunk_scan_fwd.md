# ssd_chunk_scan_fwd

## 硬件支持

| 实现 | arch22 |
| --- | --- |
| `triton` | 支持 |
| `torch_native` | 支持 |

## 函数签名

`auto` 选择 `triton`。

```python
from sgl_kernel_npu.operators.mamba import ssd_chunk_scan_fwd


def ssd_chunk_scan_fwd(
    cb, x, dt, dA_cumsum, C, states, D=None, z=None, seq_idx=None,
    chunk_indices=None, chunk_offsets=None, initial_states=None,
    out=None, cu_seqlens=None, *, impl="auto",
): ...
```

## 功能描述

将衰减后的前置状态项 `C @ prev_state` 与块内因果和 `Σ(cb[m,k] × exp(dA[m]-dA[k]) × dt[k] × x[k])` 相加。前置状态转为 `C.dtype`，缩放后的 cb 转为 `x.dtype`，矩阵乘以 FP32 累加。按需加 `D × x` 并应用 `SiLU(z)`。

单 batch packed 行传入 pseudo-chunk 元数据和 `cu_seqlens` 时，两个后端均以请求边界切分。首条请求使用 `states` 中的 chunk 入口状态。后续非空请求在起点使用对应的初态，冷前缀则跳过跨 chunk 项。这条路径可以省略 `seq_idx`。

## 参数与返回值

张量位于同一设备。`Q = ceil(L/K)`，`G` 整除 `H`。接口按需连续化 x、C 和 z 的最内维。

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `cb` | Tensor | 必填 | FP32 C×B 块 `[Bsz, Q, G, K, K]`，packed 模式须先屏蔽跨请求项。 |
| `x` | Tensor | 必填 | 浮点输入 `[Bsz, L, H, P]`。 |
| `dt`、`dA_cumsum` | Tensor | 必填 | FP32 步长及累积衰减 `[Bsz, H, Q, K]`。 |
| `C` | Tensor | 必填 | 浮点系数 `[Bsz, L, G, N]`。 |
| `states` | Tensor | 必填 | 状态传递产生的浮点 chunk 入口状态 `[Bsz, Q, H, P, N]`。 |
| `D` | Tensor | `None` | 浮点跳连系数 `[H]` 或 `[H, P]`。 |
| `z` | Tensor | `None` | 浮点门控，形状同 x。 |
| `seq_idx` | Tensor | `None` | packed 行的整数请求编号 `[Bsz, L]`。热前缀省略 `cu_seqlens` 时必填。 |
| `chunk_indices`、`chunk_offsets` | Tensor | `None` | 配对的一维整数物理 chunk 编号和偏移。packed 热前缀必填。 |
| `initial_states` | Tensor | `None` | 单 batch packed 热前缀的浮点请求初态 `[R, H, P, N]`。普通 batch 通过 `states` 接收 state passing 生成的 chunk 入口状态。 |
| `out` | Tensor | `None` | 必填的预分配浮点输出，形状同 x。输出须与 x 同设备，视图可写且元素互不重叠。同形状的带 padding 视图可用。 |
| `cu_seqlens` | Tensor | `None` | 整数请求边界 `[R+1]`，和 pseudo-chunk 元数据一起启用参数化路径。 |
| `impl` | str | `"auto"` | 可选 `"auto"`、`"triton"`、`"torch_native"`。 |

| 返回值 | 类型 | 说明 |
| --- | --- | --- |
| result | Tensor 或 `None` | 原地更新 `out`。提供 z 时返回同形状、`x.dtype` 的门控前结果，否则返回 `None`。 |

## triton 后端

Triton wrapper 按需将 pseudo-chunk 编号和偏移转换为连续张量。参数化路径从主机读取 packed 元数据，设备元数据可能引入 D2H 同步。该路径以 eager 执行验证。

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
