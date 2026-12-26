# append_window_to_topk

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 支持 | 支持 |
| `torch_native` | 支持 | 支持 |

## 函数原型

`auto` 与 `triton` 注册到同一个入口函数。所有 Tensor 必须位于同一 NPU 设备。Paged 模式下存在有效 Query（`M > 0`）时，`page_table` 至少需要一页列（`N_pages >= 1`）。

```python
from sgl_kernel_npu.operators.attention import append_window_to_topk

def append_window_to_topk(
    topk_slots,
    seq_lens,
    page_table,
    *,
    window,
    page_size,
    alignment,
    page_rows=None,
    ragged_offsets=None,
    impl="auto",
): ...
```

## 功能说明

把 DSA Indexer 选出的历史 TopK 索引与最后 `window` 个 Token 的 Sliding Window 索引拼接成一个固定宽度的索引矩阵，供下游 Sparse MLA 在同一个 Softmax 中消费。

对第 `row` 个有效 Query（`row < M`，`M = seq_lens.numel()`）：

```text
L          = max(seq_lens[row], 0)
topk_len   = min(max(L - window, 0), K)
window_len = min(L, window)
out_length = topk_len + window_len
```

- `output[row, :topk_len]` 直接拷贝 `topk_slots[row, :topk_len]`。历史 TopK 已完成 KV 地址转换，本算子不再做 Page Table 映射或排序。
- Window 的逻辑位置为 `L - window_len ... L - 1`：
  - Ragged 模式：`slot = ragged_offsets[row] + position`，`ragged_offsets` 优先于 Paged 参数。
  - Paged 模式：`page_row = page_rows[row]`（未提供时为 `row`），`slot = page_table[page_row, position // page_size] * page_size + position % page_size`。
- Window 索引紧接在有效 TopK 之后写入，而不是固定从第 `K` 列开始。
- 行尾到 `out_width - 1` 全部写 `-1`。
- `row >= M` 的 Graph Padding Row 整行写 `-1`，`lengths[row] = 0`。
- `lengths[row] = topk_len + window_len`。

输出宽度固定为：

```text
out_width = ceil((K + window) / alignment) * alignment
```

ERNIE 5.5 Flash 主路径 `K=2048`、`window=128`、`alignment=128` 时 `out_width=2176`，不随实际序列长度变化，可直接用于 Graph Capture / Replay。算子每次调用完整覆写输出（包括 Padding Row），不会残留上一次 Replay 的索引。

示例：`K=2048`、`window=128`、`L=200` 时 `topk_len=72`、`window_len=128`，输出为 `[72 个 Prefix 索引 | 128 个 Window 索引 | 1976 个 -1]`，`lengths=200`。

边界行为：

- `T=0` 时直接返回形状为 `(0, out_width)` 和 `(0,)` 的空 Tensor，不启动 Kernel。
- `M=0` 且 `T>0` 时全部为 Padding Row，不读取任何输入元数据，因此允许传入空的 `page_table`。
- Paged 模式且 `M > 0` 时要求 `N_pages >= 1`；未提供 `page_rows` 时 `page_table` 至少需要 `M` 行（`B >= M`），提供 `page_rows` 时至少需要 1 行。元信息不合法会在分发前抛出 `ValueError`/`TypeError`。
- 不修改任何输入 Tensor。
- Ragged 模式仍要求传入 `page_table` 参数，但其内容与 `page_rows` 均被忽略。

## 参数与返回值

参数在实现分发前仅在 Host 端基于元信息校验（不读取设备数据）；类型、形状、Stride 或设备不合法时抛出 `TypeError` 或 `ValueError`。

| 参数 | 类型 | Shape | Dtype | 默认值 | 描述与约束 |
| --- | --- | --- | --- | --- | --- |
| `topk_slots` | `torch.Tensor` | `[T, K]` | `torch.int32` | 必填 | 位于 NPU 的历史 TopK 物理 KV Slot；`T >= 0`、`K >= 0`，值已完成地址转换。最内层 stride 必须为 1，支持非紧密 Row Stride。不修改输入。 |
| `seq_lens` | `torch.Tensor` | `[M]` | `torch.int32` | 必填 | 同设备连续 1D Tensor；`0 <= M <= T`。每个有效 Query 的可见序列长度，负值按 0 处理；`M..T-1` 行为 Graph Padding Row。不修改输入。 |
| `page_table` | `torch.Tensor` | `[B, N_pages]` | `torch.int32` | 必填 | 同设备 2D Tensor，最内层 stride 为 1，支持非紧密 Row Stride。Paged 模式且 `M > 0` 时：`N_pages >= 1`；`page_rows` 为 `None` 时须 `B >= M`，提供 `page_rows` 时须 `B >= 1`；被引用的表项须指向可读物理 Page；Ragged 模式下被忽略。不修改输入。 |
| `window` | `int` | — | — | 必填 | 仅限关键字参数；正整数 Sliding Window 大小，拒绝 `bool`。 |
| `page_size` | `int` | — | — | 必填 | 仅限关键字参数；正整数 KV Page Size。2 的幂时使用移位/掩码查找，其他值使用整除与取余。 |
| `alignment` | `int` | — | — | 必填 | 仅限关键字参数；正整数输出宽度对齐值，`out_width = ceil((K + window) / alignment) * alignment`。 |
| `page_rows` | `torch.Tensor` 或 `None` | `[P]`，`P >= M` | `torch.int32` | `None` | 仅限关键字参数，可选；同设备连续 1D Tensor，将 Query Row `row` 映射到 `page_table[page_rows[row]]`。`None` 表示 `page_row = row`。提供 `ragged_offsets` 时忽略。不修改输入。 |
| `ragged_offsets` | `torch.Tensor` 或 `None` | `[P]`，`P >= M` | `torch.int32` | `None` | 仅限关键字参数，可选；同设备连续 1D Tensor，给出每个 Query 在 Flattened KV 中的起始 Offset。非空时优先于 `page_rows` 与 `page_table`。不修改输入。 |
| `impl` | `str` | — | — | `"auto"` | 仅限关键字参数；可选 `"auto"`、`"triton"` 或 `"torch_native"`。`auto` 选择 Triton 实现。 |

| 返回值 | 类型 | Shape | Dtype | 描述与约束 |
| --- | --- | --- | --- | --- |
| `slots` | `torch.Tensor` | `[T, out_width]` | `torch.int32` | 在 `topk_slots` 所在 NPU 设备上新分配。有效行为 `[有效 TopK \| Window Slot \| -1 Padding]`，Padding Row 整行为 `-1`。每次调用完整覆写整个缓冲区。`T=0` 返回空 `[0, out_width]` Tensor。 |
| `lengths` | `torch.Tensor` | `[T]` | `torch.int32` | 在同一 NPU 设备上新分配，保存每行有效索引数量 `topk_len + window_len`，Padding Row 为 0。`T=0` 返回空 `[0]` Tensor。 |

副作用：不修改任何输入 Tensor；`slots` 与 `lengths` 每次调用都新分配并完整覆写，因此 Graph Replay 不会残留上一次调用的索引。

当前首版以合法 Page Table / Ragged Metadata 为输入契约：有效 Query 的 Page Table 映射必须指向可读的物理 Page，转换后的 Slot 需在 int32 范围内。元数据输入仅接受 `torch.int32`。

## triton 后端

Triton-Ascend 融合 Kernel，每个 Program 处理一个完整 Query Row，分三阶段写回：先以无 Mask 的向量 Store 填充完整固定宽度的 `-1` Tile（尾部 Tile 按 `out_width` 加 Mask）；再仅在有效 TopK 长度内 Masked Store 历史索引，且前缀 Load 按 `live` 加 Mask，使 Graph Padding Row 不读取 `topk_slots`；最后在 `WINDOW_BLOCK` 个 lane 上完成 Window 位置生成、Page Table Gather（或 Ragged Offset 加法）和 Masked Store。三个阶段均按不超过 2048 lane 的分块循环处理（`FILL_BLOCK`、`PREFIX_BLOCK` 与 `WINDOW_BLOCK`，其中 `PREFIX_BLOCK` 同样对 Prefix 拷贝阶段分块），因此较大的 `K`、`window` 或 `alignment` 下各阶段的活跃向量仍保持在 Unified Buffer 预算范围内。长度计算、索引拼接与 Padding 都在同一 Kernel 内完成，每行输出被完整覆写。Kernel 只读取参数与输入元数据，不做 Host-Device 同步，不使用 `item()`，不按 Device 数据改变输出 Shape，因此支持 Graph Capture / Replay。

`page_size` 是编译期常量；当其为 2 的幂时用移位和掩码替代除法和取模，主路径 `page_size=64` 即走该路径；非 2 的幂时使用整数整除与取余。Ragged 与 Paged 通过 `RAGGED` 常量分支选择，避免运行时分支开销。

## torch_native 后端

独立的、完全 Tensor 化的 PyTorch 参考实现，不做 Python 行循环、不使用 `item()`，同时作为性能对比基线。

## 调用示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.attention import append_window_to_topk

device = "npu"
T, K, M = 8, 2048, 6
topk_slots = torch.randint(0, 1 << 20, (T, K), dtype=torch.int32, device=device)
seq_lens = torch.tensor([0, 1, 128, 200, 2176, 4096], dtype=torch.int32, device=device)
page_table = torch.arange(64 * 64, dtype=torch.int32, device=device).reshape(64, 64)

slots, lengths = append_window_to_topk(
    topk_slots,
    seq_lens,
    page_table,
    window=128,
    page_size=64,
    alignment=128,
    impl="auto",
)
print(slots.shape, lengths.tolist())  # torch.Size([8, 2176]) [0, 1, 128, 200, 2176, 2176, 0, 0]
```
