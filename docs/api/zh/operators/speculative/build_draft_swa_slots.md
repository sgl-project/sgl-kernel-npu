# build_draft_swa_slots

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 不支持 | 支持 |
| `torch_native` | 不支持 | 支持 |

默认 `impl="auto"` 与 `triton` 注册到同一入口。所有实现仅在 arch35（A5）注册，在 arch22 上调用会抛出 `UnsupportedGenerationError`。注册成功不代表所有芯片均已完成验证。

## 函数原型

```python
from sgl_kernel_npu.operators.speculative import (
    DraftSWAReplay,
    build_draft_swa_slots,
)


def build_draft_swa_slots(
    seq_lens,
    req_pool_indices,
    valid_from,
    page_table,
    slots_out,
    lengths_out,
    *,
    window,
    draft_width,
    page_size,
    ring_size=0,
    replay=None,
    impl="auto",
):
    ...
```

## 功能说明

为块非因果（block-noncausal）DSpark draft 窗口构建物理 FlashMLA KV 槽位与有效长度，原地更新 `slots_out` 和 `lengths_out` 并返回 `None`。

对每个查询行 `q`，令 `r = q // draft_width`，请求活跃时 `prefix_len = seq_lens[r]`，否则为 `0`。窗口起点为 `start = max(prefix_len - window, 0)`；若提供 `valid_from`，再与 `valid_from[req_pool_indices[r]]` 取最大值。随后 `window_len = max(prefix_len - start, 0)`，当 `prefix_len > 0` 时 `length = window_len + draft_width`，否则为 `0`。有效列（`c < length`）先覆盖尾部窗口位置 `start + c`（`c < window_len`），再覆盖 draft 块位置 `prefix_len + c - window_len`；无效列写入 `-1`。填充查询行的长度为 `0`，槽位全部为 `-1`。

支持两种 KV 寻址模式：

- **分页模式**（`ring_size == 0`）：有效位置 `p` 映射为 `page_table[r, p // page_size] * page_size + (p % page_size)`；页号无效或位置超出页表容量时写入 `-1`。
- **直接环形模式**（`ring_size > 0`）：有效位置 `p` 映射为 `req_pool_indices[r] * ring_size + (p % ring_size)`，不读取 `page_table`；请求池槽位为负时写入 `-1`。

提供 `replay` 时 `ring_size` 必须为正，且同一次 kernel 启动还会刷新图捕获拥有的 replay 缓冲区。此时 `seq_lens` 与 `req_pool_indices` 覆盖整个 graph bucket，`replay.live_requests` 为物理槽位查找使用的活跃请求前缀长度。每个 bucket 查询行写入 `swa_loc[q] = req_pool_indices[r] * ring_size + (positions[q] % ring_size)`；每个请求的首个查询行在提供 `final_seq_lens` 时写入 `actual_seq_lengths_kv[r] = max(where(seq_lens[r] > 0, final_seq_lens[r], seq_lens[r]), 1)`，在 `final_seq_lens is None` 时由经活跃掩码的原始前缀长度加 `draft_width` 推导；若提供 `cycle_state`，同时写入 `cycle_state[r] = int32(req_pool_indices[r])`。

## 参数与返回值

所有张量必须位于同一 NPU 设备。元数据非法时抛出 `ValueError`；空查询桶（`slots_out.shape[0] == 0`）直接返回。

| 参数 | 类型 | Shape / dtype | 默认值 | 描述与约束 |
| --- | --- | --- | --- | --- |
| `seq_lens` | `torch.Tensor` | `[>= live requests]`，int32 或 int64 | 必填 | 连续的每条请求前缀长度；replay 时覆盖整个 graph bucket。 |
| `req_pool_indices` | `torch.Tensor` | `[>= live requests]`，int32 或 int64 | 必填 | 连续的每条请求状态槽位索引；replay 时覆盖整个 graph bucket。 |
| `valid_from` | `torch.Tensor \| None` | `[slots]`，int32 或 int64 | 必填（可为 `None`） | 可选，按状态槽位索引的首个有效环形位置。 |
| `page_table` | `torch.Tensor` | `[rows, max_pages]`，int32 或 int64 | 必填 | 逻辑到物理页表，列 stride 为 1；`ring_size > 0` 时不使用。 |
| `slots_out` | `torch.Tensor` | `[queries, 1, sparse_width]`，int32 或 int64 | 必填 | 连续输出槽位，原地更新（无效列为 `-1`）。 |
| `lengths_out` | `torch.Tensor` | `[queries, 1]`，int32 或 int64 | 必填 | 连续输出长度，原地更新。 |
| `window` | `int` | — | 必填 | 非负 SWA 窗口长度。 |
| `draft_width` | `int` | — | 必填 | 每条请求的正 draft 查询数量。 |
| `page_size` | `int` | — | 必填 | 正页大小。 |
| `ring_size` | `int` | — | `0` | 非负直接 SWA 环形大小；提供 `replay` 时必须为正。 |
| `replay` | `DraftSWAReplay \| None` | — | `None` | 可选，同一次启动中刷新的图 replay 缓冲区。 |
| `impl` | `str` | — | `"auto"` | 可选 `"auto"`、`"triton"` 或 `"torch_native"`。 |

| 返回值 | 类型 | 描述 |
| --- | --- | --- |
| result | `None` | 原地更新 `slots_out`、`lengths_out` 以及提供的 replay 缓冲区。 |

## triton 后端

以每个查询行一个程序启动 Triton kernel（`grid = (queries,)`），将 `WINDOW`、`DRAFT_WIDTH`、`PAGE_SIZE`、`SPARSE_WIDTH`、`RING_SIZE` 特化为编译期常量。replay 指针为可选指针参数，直接环形路径不会读取 `page_table`。支持 NPU graph 捕获与 replay。Triton 后端要求 `sparse_width` 为 2 的幂，否则抛出 `ValueError`。

## torch_native 后端

独立纯 PyTorch 参考实现，对齐分页/直接环形槽位计算、填充行行为及 replay 缓冲区写入（包括 `replay.final_seq_lens is None` 时的长度推导）。

## 调用示例

```python
import torch
import torch_npu

from sgl_kernel_npu.operators import list_impls
from sgl_kernel_npu.operators.speculative import build_draft_swa_slots

seq_lens = torch.tensor([130, 0], device="npu", dtype=torch.int32)
req_pool_indices = torch.tensor([2, 0], device="npu", dtype=torch.int64)
valid_from = torch.tensor([255, 0, 127], device="npu", dtype=torch.int64)
page_table = torch.tensor([[8, 3, 5], [0, 7, 12]], device="npu", dtype=torch.int32)
slots = torch.empty((8, 1, 256), device="npu", dtype=torch.int32)
lengths = torch.empty((8, 1), device="npu", dtype=torch.int32)

print(list_impls(build_draft_swa_slots))  # ['auto', 'torch_native', 'triton']
build_draft_swa_slots(
    seq_lens,
    req_pool_indices,
    valid_from,
    page_table,
    slots,
    lengths,
    window=128,
    draft_width=4,
    page_size=128,
)
```
