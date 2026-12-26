# gather_strided_block_table

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `ascendc` | Supported | Unsupported |
| `torch_native` | Supported | Unsupported |

## Signature

`auto` selects `ascendc`.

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

## Description

Populates paged-attention block tables in-place from a request-to-token pool table. For each active batch row `0 <= r < bs` with a valid pool index `0 <= req_pool_indices[r] < max_reqs` and page `0 <= p < min(max_seq_pages, out_cols)`, it computes `out_block_tables[r, p] = req_to_token[req_pool_indices[r], p * page_size] >> log2(page_size)`. Invalid request indices, trailing page columns `p >= max_seq_pages`, and padded batch rows `r >= bs` are filled with `0`.

## Parameters and return value

All tensors must be contiguous and reside on the same NPU device.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `req_to_token` | Tensor | Required | INT32 `[max_reqs, req_stride]` request-to-token mapping. `req_stride` must be a positive multiple of 8. |
| `req_pool_indices` | Tensor | Required | INT32 or INT64 `[num_reqs]` request row indices (`num_reqs >= bs`). |
| `out_block_tables` | Tensor | Required | INT32 `[total_out_rows, out_cols]` output block table mutated in-place (`total_out_rows >= bs`). |
| `bs` | int | Required | Number of active requests (`0 <= bs <= total_out_rows`). |
| `max_seq_pages` | int | Required | Maximum page count to gather per active request. |
| `page_size` | int | Required | Power-of-two KV cache page size in `[8, 65536]`. |
| `block_dim` | int | `0` | AscendC vector core count. `0` uses `min(aiv_cores, total_out_rows)`. |
| `impl` | str | `"auto"` | Implementation to use (`"auto"`, `"ascendc"`, or `"torch_native"`). |

| Return | Type | Description |
| --- | --- | --- |
| `out_block_tables` | Tensor | Mutated INT32 `[total_out_rows, out_cols]` paged-attention block table. |

## ascendc backend

- Fuses strided 32-byte DMA gathers, right shifts by `log2(page_size)`, column tail zeroing, and padded-row zeroing into a single AIV kernel launch without temporary allocations.
- Positive `block_dim` values must not exceed the device vector core count.

## torch_native backend

- Zeroes `out_block_tables` and gathers page-aligned entries with masked PyTorch indexing and bitwise right shifts.

## Example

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
