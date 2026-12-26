# build_ring_commit_inject_layout_triton

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 支持 | 支持 |
| `torch_native` | 支持 | 支持 |

默认 `impl="auto"` 与 `triton` 注册到同一入口。注册成功不代表所有芯片均已完成验证。

## 函数原型

```python
from sgl_kernel_npu.operators.speculative import build_ring_commit_inject_layout_triton

def build_ring_commit_inject_layout_triton(
    *,
    commit_lens,
    stride,
    ring_stride,
    req_pool_indices=None,
    prefix_lens=None,
    block_pos_offsets=None,
    state_slots=None,
    positions=None,
    impl="auto",
):
    ...
```

## 功能说明

在单次融合 Triton kernel 启动中计算 DSpark 投机验证阶段每条请求的 SWA 环形槽位索引（`swa_loc`）和 token 位置（`positions`）。对于展平位置 `i = r * stride + c`：

- 未提交位置（`c >= commit_lens[r]`）写入 `swa_loc[i] = -1`。
- 已提交位置按 `slot * ring_stride + (pos % ring_stride)` 计算环形槽位索引，并保持与 `torch.remainder` 一致的向下取模语义（兼容负数哨兵位置）。

支持两种互斥调用模式：

- **标准模式**（`positions is None`）：传入 `req_pool_indices`、`prefix_lens` 与 `block_pos_offsets`，计算 `pos = prefix_lens[r] + block_pos_offsets[c]` 并输出 `(swa_loc, positions)`（`torch.int32`、`torch.int64`）。
- **预计算模式**（`positions is not None`）：传入已暂存的逐 token `positions` 与 `state_slots`（且 `req_pool_indices`、`prefix_lens`、`block_pos_offsets` 为 `None`），直接计算 `swa_loc`（`torch.int32`）而不重复写回 `positions`。

## 参数与返回值

| 参数 | 类型 | Shape / dtype | 默认值 | 描述与约束 |
| --- | --- | --- | --- | --- |
| `commit_lens` | `torch.Tensor` | `[B]`，int32 或 int64 | 必填 | NPU 上每条请求的已提交 token 数量。 |
| `stride` | `int` | — | 必填 | 单请求验证/提交窗口宽度（`>= 0`）。 |
| `ring_stride` | `int` | — | 必填 | 单请求 SWA 环形缓冲区容量（`> 0`）。 |
| `req_pool_indices` | `torch.Tensor \| None` | `[B]`，int32 或 int64 | `None` | 每条请求的状态槽位索引（仅标准模式）。 |
| `prefix_lens` | `torch.Tensor \| None` | `[B]`，int32 或 int64 | `None` | 每条请求的前缀长度（仅标准模式）。 |
| `block_pos_offsets` | `torch.Tensor \| None` | `[>= stride]`，int32 或 int64 | `None` | 窗口内列偏移量（仅标准模式）。 |
| `state_slots` | `torch.Tensor \| None` | `[B * stride]`，int32 或 int64 | `None` | 展平后的逐 token 状态槽位索引（仅预计算模式）。 |
| `positions` | `torch.Tensor \| None` | `[B * stride]`，int32 或 int64 | `None` | 展平后的预计算逐 token 位置（仅预计算模式）。 |
| `impl` | `str` | — | `"auto"` | 可选 `"auto"`、`"triton"` 或 `"torch_native"`。 |

| 返回值 | 类型 | Shape / dtype | 描述 |
| --- | --- | --- | --- |
| `swa_loc` | `torch.Tensor` | `[B * stride]`，`torch.int32` | 每个 token 对应的 SWA 环形 KV 槽位（未提交位为 `-1`）。 |
| `positions` | `torch.Tensor` | `[B * stride]`，标准模式为 `torch.int64` / 预计算模式保持输入 dtype | 展平后的 token 位置索引。 |

## triton 后端

将 `arange`、`broadcast`、`mul`、`remainder`、`add`、`lt`、`fill`、`where` 与 `cast` 融合为单次 2D 分块 `AI_VECTOR_CORE` Triton kernel 启动，配置 `do_not_specialize=["ring_stride", "stride", "bs"]`、编译期 `PRECOMPUTED_POSITIONS` 特化分支以及针对 2 的幂 `ring_stride` 的位与快速路径（`IS_POW2_RING`）。

## torch_native 后端

使用 `torch.remainder`、`torch.arange` 与 `torch.where` 计算完全等价的 `(swa_loc, positions)`。

## 调用示例

```python
import torch
import torch_npu

from sgl_kernel_npu.operators import list_impls
from sgl_kernel_npu.operators.speculative import build_ring_commit_inject_layout_triton

req_pool_indices = torch.tensor([1, 3], device="npu", dtype=torch.int32)
prefix_lens = torch.tensor([62, 128], device="npu", dtype=torch.int32)
block_pos_offsets = torch.arange(6, device="npu", dtype=torch.int32)
commit_lens = torch.tensor([4, 2], device="npu", dtype=torch.int32)

print(list_impls(build_ring_commit_inject_layout_triton))  # ['auto', 'torch_native', 'triton']
common = dict(
    req_pool_indices=req_pool_indices,
    prefix_lens=prefix_lens,
    block_pos_offsets=block_pos_offsets,
    commit_lens=commit_lens,
    stride=6,
    ring_stride=64,
)
out_default = build_ring_commit_inject_layout_triton(**common)
out_triton = build_ring_commit_inject_layout_triton(**common, impl="triton")
out_native = build_ring_commit_inject_layout_triton(**common, impl="torch_native")
for d, t, n in zip(out_default, out_triton, out_native):
    assert torch.equal(d, t) and torch.equal(t, n)
```
