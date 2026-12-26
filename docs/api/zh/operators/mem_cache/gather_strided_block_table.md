# gather_strided_block_table

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `ascendc` | 支持 | 不支持 |
| `torch_native` | 支持 | 不支持 |

## 函数签名

`auto` 选择 `ascendc`。

```python
from sgl_kernel_npu.operators.mem_cache import gather_strided_block_table


def gather_strided_block_table(
    req_to_token,
    req_pool_indices,
    out_block_tables,
    bs,
    max_seq_pages,
    page_size,
    block_dim=0,
    *,
    impl="auto",
): ...
```

## 功能描述

从请求到 token 的映射表中按页步长原地收集分页注意力块表（block table）。对每个有效活跃请求行 `0 <= r < bs`（满足 `0 <= req_pool_indices[r] < max_reqs`）及页索引 `0 <= p < min(max_seq_pages, out_cols)`，计算 `out_block_tables[r, p] = req_to_token[req_pool_indices[r], p * page_size] >> log2(page_size)`。无效请求索引、超出 `max_seq_pages` 的尾部列以及 `r >= bs` 的填充行均写 `0`。

## 参数与返回值

所有输入与输出张量必须连续且位于同一 NPU 设备。

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `req_to_token` | Tensor | 必填 | INT32 `[max_reqs, req_stride]` 请求 token 槽位表，`req_stride` 为 8 的正整数倍。 |
| `req_pool_indices` | Tensor | 必填 | INT32 或 INT64 `[num_reqs]` 请求池行索引（`num_reqs >= bs`）。 |
| `out_block_tables` | Tensor | 必填 | INT32 `[total_out_rows, out_cols]` 原地写入的输出块表（`total_out_rows >= bs`）。 |
| `bs` | int | 必填 | 当前批次活跃请求数（`0 <= bs <= total_out_rows`）。 |
| `max_seq_pages` | int | 必填 | 每个活跃请求最多收集的页数。 |
| `page_size` | int | 必填 | KV 缓存页大小，必须为 `[8, 65536]` 内的 2 的幂。 |
| `block_dim` | int | `0` | AscendC 向量核数。`0` 表示使用 `min(aiv_cores, total_out_rows)`。 |
| `impl` | str | `"auto"` | 实现选择（`"auto"`、`"ascendc"` 或 `"torch_native"`）。 |

| 返回值 | 类型 | 说明 |
| --- | --- | --- |
| `out_block_tables` | Tensor | 原地更新后的 INT32 `[total_out_rows, out_cols]` 分页注意力块表。 |

## ascendc 后端

- 在单次 AIV 核函数发射内融合跨步 32B DMA 收集、`log2(page_size)` 右移、列尾清零与填充行清零，无需额外临时显存分配。
- 正数 `block_dim` 不能超过设备可用向量核数。

## torch_native 后端

- 先将 `out_block_tables` 清零，再通过带掩码的 PyTorch 索引与算术右移写入有效页块号。

## 示例

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.mem_cache import gather_strided_block_table

req_to_token = torch.arange(0, 4 * 256, dtype=torch.int32, device="npu").reshape(4, 256)
req_pool_indices = torch.tensor([2, 0], dtype=torch.int32, device="npu")
out_block_tables = torch.full((4, 8), -1, dtype=torch.int32, device="npu")
gather_strided_block_table(
    req_to_token,
    req_pool_indices,
    out_block_tables,
    bs=2,
    max_seq_pages=4,
    page_size=64,
    impl="ascendc",
)
```
