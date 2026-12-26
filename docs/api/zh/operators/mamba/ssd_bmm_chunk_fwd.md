# ssd_bmm_chunk_fwd

计算 Mamba2 SSD scan 所需的 chunk 内成对点积。

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 支持 | 支持 |
| `torch_native` | 支持 | 支持 |

## 函数原型

```python
from sgl_kernel_npu.operators.mamba import ssd_bmm_chunk_fwd

def ssd_bmm_chunk_fwd(
    a, b, chunk_size, seq_idx=None, causal=False, output_dtype=None, *, impl="auto",
): ...
```

`auto` 选择 Triton。

## 功能说明

按 chunk 和 group 计算 `a @ b.T`，使用 FP32 累积。已计算区域内，尾部补齐位置及不同请求 ID 的 token 对结果为零。启用 `causal=True` 时，对角线和下三角有定义，完全位于对角线上方的 tile 可以跳过。

## 参数与返回值

张量位于同一 NPU 设备。支持普通 strided 布局，具体连续化见后端说明。

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `a`、`b` | 浮点 Tensor | 必填 | 形状均为 `[B, L, F]` 或 `[B, L, G, F]`。任一输入为 BF16 时点积用 BF16，否则依次选 FP16、FP32。 |
| `chunk_size` | int | 必填 | 正整数 chunk 长度 `K` |
| `seq_idx` | 整数 Tensor | `None` | `[B, L]`，逐 token 请求 ID；支持 uint8/16/32/64、int8/16/32/64，设备与 `a` 相同 |
| `causal` | bool | `False` | 第五个位置参数，可跳过完全位于对角线上方的 tile。 |
| `output_dtype` | torch.dtype | `None` | 默认取 `a.dtype`，位于 `causal` 之后，可作为第六个位置参数传入。 |
| `impl` | str | `auto` | `auto`、`triton` 或 `torch_native` |


| 返回值 | 形状与类型 | 说明 |
| --- | --- | --- |
| `out` | `[B, C, K, K]` 或 `[B, C, G, K, K]` | 指定 dtype 的 chunk 内点积 |

## triton 后端

输入的 token 维和 feature 维均为非单位 stride 时，在 tiled 点积前连续化。启用 `causal=True` 时，仅保证对角线和下三角有定义，完全位于对角线上方的 tile 可能被跳过。

## torch_native 后端

用 PyTorch 计算完整矩阵块；即使启用 `causal=True`，整个块的所有元素均有定义。

## 示例

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.mamba import ssd_bmm_chunk_fwd

a = torch.ones(1, 129, 2, 128, device="npu", dtype=torch.bfloat16)
b = torch.ones_like(a)
cb = ssd_bmm_chunk_fwd(a, b, 128, output_dtype=torch.float32, causal=True, impl="triton")
```
