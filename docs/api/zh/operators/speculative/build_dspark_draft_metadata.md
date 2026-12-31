# build_dspark_draft_metadata

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 支持 | 支持 |
| `torch_native` | 支持 | 支持 |

默认 `impl="auto"` 与 `triton` 注册到同一入口。注册成功不代表所有芯片均已完成验证。

## 函数原型

```python
from sgl_kernel_npu.operators.speculative import build_dspark_draft_metadata

def build_dspark_draft_metadata(
    *,
    positions,
    seq_lens,
    final_lens,
    req_pool,
    start_pos,
    seqused,
    actual_kv,
    sparse_indices,
    sparse_lengths,
    swa_loc,
    page_table,
    num_reqs,
    window,
    draft_width,
    ring,
    page_size,
    valid_from=None,
    impl="auto",
):
    ...
```

## 功能说明

在单次可入图的融合算子启动中，原地构建 DSpark 草稿验证阶段（SWA 环形缓冲区模式）所需的全部重放元数据。所有输出均原地写入调用方预分配的持久缓冲区，满足 NPUGraph 捕获与重放的固定设备地址约束，全程无主机同步。

对于批量大小为 `B`（展平后共 `T = B * draft_width` 行，其中 `request = row // draft_width`、`j = row % draft_width`）的请求：

- **逐 token SWA 稀疏索引与有效长度**（`sparse_indices`、`sparse_lengths`）：对有效行（`row < num_reqs * draft_width`）且 `prefix = seq_lens[request] > 0` 的请求，计算 `start = max(prefix - window, 0)`（提供 `valid_from` 时进一步与 `valid_from[req_pool[request]]` 取最大值）、`window_len = max(prefix - start, 0)` 及 `length = window_len + draft_width`。前缀窗口与草稿块索引按 `ring` 取模回绕，超出 `length` 的列写 `-1`；零长度或 padding 行写入 `length = 0`、第 `0` 列为 `0`、其余列为 `-1`。
- **逐 token SWA 环形槽位索引**（`swa_loc`）：按 `req_pool[request] * ring + (positions[row] % ring)` 计算，采用与 `torch.remainder` 一致的向下取模语义。
- **逐请求标量与固定环形页表**（`start_pos`、`seqused`、`actual_kv`、`page_table`）：仅由每条请求的首行（`j == 0`）写入，避免并发重复写：
  - `start_pos[request] = seq_lens[request]`
  - `seqused[request]`：若 `final_lens[request] > draft_width` 则为 `draft_width`，否则为 `0`
  - `actual_kv[request] = max(final_lens[request] if live else seq_lens[request], 1)`
  - `page_table[request, q] = req_pool[request] * (ring // page_size) + (q % (ring // page_size))`（仅更新 `request < num_reqs` 的行，`>= num_reqs` 的行保持不变）。

## 参数与返回值

| 参数 | 类型 | Shape / dtype | 默认值 | 描述与约束 |
| --- | --- | --- | --- | --- |
| `positions` | `torch.Tensor` | `[T]`，int32 或 int64 | 必填 | 展平后的逐 token 位置（`T = B * draft_width <= 65535`）。 |
| `seq_lens` | `torch.Tensor` | `[B]`，int32 或 int64 | 必填 | 每条请求的前缀长度。 |
| `final_lens` | `torch.Tensor` | `[B]`，int32 或 int64 | 必填 | 每条请求的最终序列长度（`prefix + draft_width`）。 |
| `req_pool` | `torch.Tensor` | `[B]`，int32 或 int64 | 必填 | 每条请求的状态池槽位索引。 |
| `start_pos` | `torch.Tensor` | `[>= B]`，`torch.int32` | 必填 | 连续的原地输出缓冲区，写入每条请求的起始位置。 |
| `seqused` | `torch.Tensor` | `[>= B]`，`torch.int32` | 必填 | 连续的原地输出缓冲区，写入每条请求的草稿查询长度。 |
| `actual_kv` | `torch.Tensor` | `[>= B]`，`torch.int32` | 必填 | 连续的原地输出缓冲区，写入每条请求截断到 `>= 1` 的 KV 长度。 |
| `sparse_indices` | `torch.Tensor` | `[>= T, 1, W]` 或 `[>= T, W]`，`torch.int32` | 必填 | 连续的原地输出缓冲区，写入 SWA 环形稀疏 KV 索引（`W >= window + draft_width`）。 |
| `sparse_lengths` | `torch.Tensor` | `[>= T, 1]` 或 `[>= T]`，`torch.int32` | 必填 | 连续的原地输出缓冲区，写入每行有效稀疏 KV 长度。 |
| `swa_loc` | `torch.Tensor` | `[>= T]`，`torch.int64` | 必填 | 连续的原地输出缓冲区，写入逐 token SWA 环形槽位位置。 |
| `page_table` | `torch.Tensor` | `[>= B, P]`，`torch.int32` | 必填 | 末维步长为 1 的原地输出缓冲区（`P > 0`）；仅更新前 `num_reqs` 行。 |
| `num_reqs` | `int` | — | 必填 | 有效（非 padding）请求数（`0 <= num_reqs <= B`）。 |
| `window` | `int` | — | 必填 | SWA 滑动窗口大小（`>= 0`）。 |
| `draft_width` | `int` | — | 必填 | 单请求草稿块 token 数（`> 0`）。 |
| `ring` | `int` | — | 必填 | 单请求 SWA 环形缓冲区容量（`> 0`，需被 `page_size` 整除）。 |
| `page_size` | `int` | — | 必填 | KV 缓存页大小（`> 0`）。 |
| `valid_from` | `torch.Tensor \| None` | `[pool_cap]`，int32 或 int64 | `None` | 可选的逐槽位最早有效前缀位置。 |
| `impl` | `str` | — | `"auto"` | 可选 `"auto"`、`"triton"` 或 `"torch_native"`。 |

| 返回值 | 类型 | 描述 |
| --- | --- | --- |
| `None` | `None` | 7 个输出缓冲区均在原地更新。 |

## triton 后端

以 1D 网格 `(T,)` 启动单次融合 Triton kernel（`num_warps=4`），配置 `do_not_specialize=["RAW_ROWS", "RAW_REQ", "PAGE_STRIDE"]` 与编译期 `HAS_VALID_FROM` 特化分支；当 `ring` 或 `ring // page_size` 为 2 的幂时自动启用位与快速路径（`IS_POW2_RING`、`IS_POW2_RING_PAGES`）。

## torch_native 后端

使用向量化 PyTorch 算子原地更新全部 7 个缓冲区，语义与 `triton` 后端严格等价（支持 CPU 与 NPU 设备）。

## 调用示例

```python
import torch
import torch_npu

from sgl_kernel_npu.operators import list_impls
from sgl_kernel_npu.operators.speculative import build_dspark_draft_metadata

bs, draft_width, window, ring, page_size, sparse_width = 4, 4, 8, 64, 16, 128
t = bs * draft_width
pages = ring // page_size

seq_lens = torch.tensor([10, 68, 3, 0], device="npu", dtype=torch.int32)
positions = (
    seq_lens.to(torch.int64).unsqueeze(1)
    + torch.arange(draft_width, device="npu", dtype=torch.int64)
).reshape(-1)
final_lens = seq_lens + draft_width
req_pool = torch.tensor([1, 2, 3, 0], device="npu", dtype=torch.int64)
valid_from = torch.tensor([0, 4, 65, 0, 65], device="npu", dtype=torch.int32)

print(list_impls(build_dspark_draft_metadata))  # ['auto', 'torch_native', 'triton']

def alloc_outputs():
    return dict(
        start_pos=torch.zeros((bs,), device="npu", dtype=torch.int32),
        seqused=torch.zeros((bs,), device="npu", dtype=torch.int32),
        actual_kv=torch.zeros((bs,), device="npu", dtype=torch.int32),
        sparse_indices=torch.zeros((t, 1, sparse_width), device="npu", dtype=torch.int32),
        sparse_lengths=torch.zeros((t, 1), device="npu", dtype=torch.int32),
        swa_loc=torch.zeros((t,), device="npu", dtype=torch.int64),
        page_table=torch.zeros((bs, pages), device="npu", dtype=torch.int32),
    )

common = dict(
    positions=positions,
    seq_lens=seq_lens,
    final_lens=final_lens,
    req_pool=req_pool,
    num_reqs=3,
    window=window,
    draft_width=draft_width,
    ring=ring,
    page_size=page_size,
    valid_from=valid_from,
)
out_triton = alloc_outputs()
out_native = alloc_outputs()
build_dspark_draft_metadata(**common, **out_triton, impl="triton")
build_dspark_draft_metadata(**common, **out_native, impl="torch_native")
for name in out_triton:
    assert torch.equal(out_triton[name], out_native[name])
```
