# ssd_state_passing_fwd

在 Mamba2 SSD prefill 的各物理 chunk 之间传递递归状态。

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 支持 | 不支持 |
| `torch_native` | 支持 | 不支持 |

## 函数签名

```python
from sgl_kernel_npu.operators.mamba import ssd_state_passing_fwd

def ssd_state_passing_fwd(
    states, dA_cumsum, initial_states=None, seq_idx=None, chunk_size=None,
    out_dtype=None, is_cont_batched=False, chunk_offsets=None, *, impl="auto",
): ...
```

`auto` 选择 Triton。

## 功能说明

每个 chunk 先记录入口状态，再以 FP32 计算 `exp(decay) * incoming + states[chunk]`。普通 batch 使用零状态或对应行的初态。packed 冷启动在 chunk 尾部请求变化时清除之前的贡献。packed 热启动从尾部请求的初态开始，并减去请求起点之前的累计衰减。scan 会在 packed 请求起点使用对应请求的初态。

## 参数

张量位于同一 NPU 设备。支持普通 strided 布局。

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `states` | 浮点 Tensor | 必填 | `[B, C, H, D]` chunk 状态贡献，其中 `D = headdim * dstate` |
| `dA_cumsum` | FP32 Tensor | 必填 | `[B, H, C, K]` 累计衰减，补齐位置保持最后一个 token 的值 |
| `initial_states` | 浮点 Tensor | `None` | 普通 batch 用 `[B, H, D]`，单 packed 行用 `[R, H, D]` |
| `seq_idx` | 整数 Tensor | `None` | `[B, L]`。packed 请求 ID 单调不减，允许空请求导致跳号。 |
| `chunk_size` | int | `None` | 省略时取 `dA_cumsum.shape[-1]` |
| `out_dtype` | torch.dtype | `None` | 入口状态的 dtype，默认取 `states.dtype` |
| `is_cont_batched` | bool | `False` | 按 packed 请求解释初态 |
| `chunk_offsets` | 整数 Tensor | `None` | 一维逻辑 chunk 起点在物理 chunk 内的偏移。packed 热启动时为兼容 SGLang 接口而必填。两个后端都从 `seq_idx` 推导偏移。 |
| `impl` | str | `auto` | `auto`、`triton` 或 `torch_native` |

## 返回值

| 返回值 | 形状与类型 | 说明 |
| --- | --- | --- |
| `entry_states` | `[B, C, H, D]` | 入口状态，dtype 取 `out_dtype` 或 `states.dtype` |
| `final_states` | `[B, H, D]` FP32 | 最后一个 chunk 更新后的状态 |

## Triton 后端

按 head 和状态 tile 运行递推，packed 热启动从 token ID 查找块尾请求的起点。

## Torch-native 后端

用 PyTorch 计算递推，并直接根据请求 ID 推导 packed 边界。

## 示例

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.mamba import ssd_state_passing_fwd

states = torch.ones(1, 2, 4, 64, device="npu", dtype=torch.bfloat16)
dA = -torch.ones(1, 4, 2, 128, device="npu", dtype=torch.float32)
entry, final = ssd_state_passing_fwd(states, dA, impl="triton")
```
