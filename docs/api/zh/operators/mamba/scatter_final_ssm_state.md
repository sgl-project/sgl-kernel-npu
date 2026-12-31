# scatter_final_ssm_state

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 支持 | 未验证 |
| `torch_native` | 支持 | 未验证 |

## 函数签名

`auto` 选择 `triton`。

```python
from sgl_kernel_npu.operators.mamba import scatter_final_ssm_state


def scatter_final_ssm_state(
    ssm_states,
    final_state,
    source_indices,
    *,
    impl="auto"
): ...
```

## 功能描述

将 `[N, H, V, K]` 的末态递推状态原地写入 `ssm_states[source_indices]`，按真实源/目标步幅寻址（支持 `(-1, -2)` 转置视图）并自动将 `final_state` 转换为 `ssm_states.dtype`。`source_indices` 中的负值跳过对应序列；使用 `triton` 后端（`auto` 默认）可在设备端跳过负索引，避免 Prefill 每层触发 `nonzero()` D2H 流同步，且支持图捕获与回放。

## 参数与返回值

所有张量须位于同一设备；`triton` 后端要求输入位于 NPU 设备。

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `ssm_states` | Tensor | `Required` | 可写 `float16`/`bfloat16`/`float32` 持久状态池 `[pool, H, V, K]`。 |
| `final_state` | Tensor | `Required` | Prefill/Extend 产出的 `float16`/`bfloat16`/`float32` 末态 `[N, H, V, K]`。 |
| `source_indices` | Tensor | `Required` | `int32` 或 `int64` 目标槽位索引 `[N]`；负值跳过对应序列，非负值须互不重复且位于 `[0, pool)` 内。 |
| `impl` | str | `'auto'` | `auto` 选择 `triton`；可显式选择后端。 |

| 返回值 | 类型 | 说明 |
| --- | --- | --- |
| result | Tensor | 原 `ssm_states` 张量，已原地更新。 |

## triton 后端

- 在设备端判断 `source_indices[seq_id] < 0`，消除 `nonzero()` D2H 流同步并支持图捕获与回放。
- 针对连续 `(H, V, K)` 状态池使用合并 1D 访存快路径，转置或任意非连续布局回退到按 V/K 分块的通用 2D 跨步核。

## torch_native 后端

- 使用 `nonzero()` 筛选有效槽位，通过 `index_select()` 收集并转换 dtype 后调用 `index_copy_()` 写回。
- 由于 PyTorch `nonzero()` 的输出尺寸依赖数据内容并会触发 D2H 流同步，NPU 图捕获与无同步 Prefill 请使用 `triton` 实现。

## 示例

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.mamba import scatter_final_ssm_state

pool = torch.zeros(16, 4, 128, 128, device="npu", dtype=torch.bfloat16)
final_state = torch.randn(2, 4, 128, 128, device="npu", dtype=torch.float32)
slots = torch.tensor([3, -1], device="npu", dtype=torch.int64)
scatter_final_ssm_state(pool, final_state, slots, impl="triton")
```
