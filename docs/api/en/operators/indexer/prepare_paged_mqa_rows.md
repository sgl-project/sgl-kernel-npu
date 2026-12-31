# prepare_paged_mqa_rows

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Unsupported | Supported |
| `torch_native` | Unsupported | Supported |

## Signature

```python
from sgl_kernel_npu.operators.indexer import prepare_paged_mqa_rows

def prepare_paged_mqa_rows(final_lens, cu_query_lens, page_table, rows, compress_ratio, *, impl="auto"):
    ...
```

## Description

Expand a batch for decode or multi-token verification. Each query sees the final request length minus the later queries in that request. Clamp at zero and divide by the compression ratio, rounding down. Padded rows use owner B, length zero and zero pages.

## Parameters and return value

Use tensors on the same Ascend 950 NPU. Use contiguous inputs unless stated otherwise.

| Parameter | Type | Shape | Dtype | Default | Description and constraints |
| --- | --- | --- | --- | --- | --- |
| `final_lens` | `torch.Tensor` | `[B]` | `int32, int64` | Required | Final KV lengths before compression. |
| `cu_query_lens` | `torch.Tensor` | `[B + 1]` | `int32, int64` | Required | Nondecreasing query offsets starting at zero. Repeat an offset for an empty request. |
| `page_table` | `torch.Tensor` | `[B, L]` | `int32, int64` | Required | Physical pages per request. Extra rows and strided columns are allowed. |
| `rows` | `int` | — | — | Required | Output row count R, at least the last query offset. |
| `compress_ratio` | `int` | — | — | Required | Tokens per compressed key, 1 or 2. |
| `impl` | `str` | — | — | `"auto"` | Keyword-only. `"auto"` selects `"triton"`. |

| Return value | Type | Shape | Dtype | Description and constraints |
| --- | --- | --- | --- | --- |
| `lengths` | `torch.Tensor` | `[R, 1]` | `int32` | Visible compressed key counts. |
| `owners` | `torch.Tensor` | `[R]` | `int32` | Zero-based request IDs. |
| `pages` | `torch.Tensor` | `[R, L]` | `int32` | Page table expanded to query rows. |

## triton backend

Triton finds the request for each row and copies its page IDs. For [dense metadata](paged_mqa_logits_metadata.md), pass `lengths, pages, owners` in that order.

## torch_native backend

Uses `torch.searchsorted` on offsets and indexes the padded page table.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.indexer import prepare_paged_mqa_rows

final = torch.tensor([8, 12, 6], dtype=torch.int32, device="npu")
cu = torch.tensor([0, 2, 2, 4], dtype=torch.int32, device="npu")
table = torch.tensor([[2], [3], [5]], dtype=torch.int32, device="npu")
lengths, owners, pages = prepare_paged_mqa_rows(final, cu, table, 5, 2, impl="auto")
assert lengths.flatten().tolist() == [3, 4, 2, 3, 0]
assert owners.tolist() == [0, 0, 2, 2, 3]
```
