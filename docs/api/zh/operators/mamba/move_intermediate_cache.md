# move_intermediate_cache

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 支持 | 支持 |
| `torch_native` | 支持 | 支持 |

## 函数签名

`auto` 选择 `triton`。

```python
from sgl_kernel_npu.operators.mamba import move_intermediate_cache


def move_intermediate_cache(
    ssm_states,
    intermediate_state_cache,
    dst_indices_tensor,
    src_indices_tensor,
    last_steps_tensor,
    h_block_size=2,
    *,
    track_indices_tensor=None,
    track_steps_tensor=None,
    impl="auto"
): ...
```

## 功能描述

跨所有层将指定投机快照复制到持久 SSM 缓存。主快照步数为负时仅跳过主写入。每个头按连续 V*K 物理存储复制；逻辑 V/K 转置的目标应使用 move_intermediate_cache_kda。

同时传入两个 track 参数，可从同一源槽额外写入一份检查点快照。两个步数独立生效。同一请求的两次写入若指向同一槽，最后写入检查点。不同请求的所有写入目标必须互不重叠，包括主目标槽和检查点槽。

当批次较小、向量核有余量时，Triton 将每个请求的不同层分配给多个程序实例并行回写。批次较大时，每个请求由一个程序实例处理。

## 参数与返回值

所有张量须位于同一 NPU 设备。

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `ssm_states` | Tensor | `Required` | 可写浮点持久状态 [layers,pool,H,V,K]。 |
| `intermediate_state_cache` | Tensor | `Required` | 浮点 [layers,pool,steps,H,V,K]，H/V/K 内部连续。 |
| `dst_indices_tensor` | Tensor | `Required` | 整数目标槽 [requests]，并发请求目标应互不重复。 |
| `src_indices_tensor` | Tensor | `Required` | 整数源槽 [requests]。 |
| `last_steps_tensor` | Tensor | `Required` | 整数快照步数 [requests]，负值仅跳过主写入。 |
| `h_block_size` | int | `2` | 头分块大小，不改变计算结果。 |
| `track_indices_tensor` | Tensor 或 None | `None` | 整数检查点目标槽 [requests]，不得与其他请求的主目标槽或检查点槽重复。 |
| `track_steps_tensor` | Tensor 或 None | `None` | 整数检查点步数 [requests]，负值仅跳过检查点写入。 |
| `impl` | str | `'auto'` | auto 选择 triton；可显式选择后端。 |

| 返回值 | 类型 | 说明 |
| --- | --- | --- |
| result | Tensor | 原 ssm_states 张量，已原地更新。 |

## triton 后端

- 在一次启动中执行两次写入，两个步数相同且非负时每个源数据块仅读取一次。
- 按层和请求复制选定的快照，head 内按 V/K 的物理顺序写入。

## torch_native 后端

- 分别按步数掩码筛选，先写主快照，再写检查点。
- 使用有效 step 掩码筛选请求，通过 PyTorch 索引读取指定层、槽位和 step。
- 通过 `as_strided` 视图写入目标 head 内的 V/K 物理存储。

## 示例

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.mamba import move_intermediate_cache

state = torch.zeros(2, 4, 2, 128, 128, device="npu", dtype=torch.bfloat16)
snapshots = torch.randn(2, 4, 3, 2, 128, 128, device="npu", dtype=state.dtype)
slot = torch.tensor([1], device="npu", dtype=torch.int32)
step = torch.tensor([2], device="npu", dtype=torch.int32)
move_intermediate_cache(state, snapshots, slot, slot, step, impl="triton")
```
