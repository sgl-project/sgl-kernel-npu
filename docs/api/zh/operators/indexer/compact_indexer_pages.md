# compact_indexer_pages

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 支持 | 不支持 |
| `torch_native` | 支持 | 未验证 |

## 函数签名

```python
from sgl_kernel_npu.operators.indexer import compact_indexer_pages

compact_indexer_pages(blocks, query_offsets, kv_lengths, block_table, num_key_pages, *, candidate_lengths=None, impl="auto")
```

## 功能说明

将每页 64 个键的物理池中的 8 键候选块转为逐查询虚拟页表。虚拟池内每个键连续存放两份，每个虚拟页包含 16 行。算子不构造键副本，也不执行索引打分。

请求 `b` 中第 `r` 行查询的可见前缀右边界为 `kv_lengths[b] - query_offsets[b+1] + r + 1`（不含）。过滤无效块、越界物理页及重复逻辑块，仅保留第一次出现的位置。完整块保持原顺序，唯一可能的尾部不足一块时放在最后。

## 参数及返回值

输入张量均为同设备 int32，除 `block_table` 的行间距外须连续。

| 参数 | 类型或形状 | 含义 |
| --- | --- | --- |
| `blocks` | `[rows, 1, 2048]` | 逻辑块编号，负数无效。 |
| `query_offsets` | `[requests + 1]` | 从零开始的非递减查询边界，最后一个请求之后为填充行。 |
| `kv_lengths` | `[requests]` | 1 至 64 个请求的最终逻辑键数。 |
| `block_table` | `[requests, pages]` | 物理页编号，1 至 2048 列。 |
| `num_key_pages` | int | 实际物理页数，1 至 4096。 |
| `candidate_lengths` | `[rows, 1]` 或 None | 每行有效候选前缀长度。若生产者仅预留空长度张量并用 -1 填充，则省略。 |
| `impl` | str | `auto` 和 `triton` 与候选块生成算子一样仅支持 arch22，`torch_native` 选择参考实现。 |

返回 `(logical, physical, used, launch)`。前两项分别为补零的 `[rows, 2048]` 逻辑块号和虚拟页号。物理页 `p` 内的逻辑块 `b` 对应虚拟页 `8*p + b%8`。两个 `[rows]` 长度均为**复制后的行数**，不是逻辑键数。空行 `used` 为零，`launch = max(used, 1)` 可供启动时占位，恢复结果时须按 `used` 过滤。

## triton 后端

将逻辑块编号和原始位置一起排序去重，然后按完整块、尾块、无效块对位置排序。页表查找前检查边界。

## torch_native 后端

用稳定排序、索引读取、累积计数和分散写入构造两张表。

## 示例

```python
import torch
from sgl_kernel_npu.operators.indexer import compact_indexer_pages

blocks = torch.full((1, 1, 2048), -1, device="npu", dtype=torch.int32)
blocks[0, 0, :3] = blocks.new_tensor([1, 0, 1])
logical, physical, used, launch = compact_indexer_pages(
    blocks, blocks.new_tensor([0, 1]), blocks.new_tensor([10]), blocks.new_tensor([[2]]), 3
)
assert logical[0, :2].tolist() == [0, 1]
assert physical[0, :2].tolist() == [16, 17]
assert used.item() == launch.item() == 20
```
