# paged_sparse_mqa_logits_metadata

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `deepgemm` | Unsupported | Supported |
| `torch_native` | Unsupported | Supported |

## Signature

```python
from sgl_kernel_npu.operators.indexer import paged_sparse_mqa_logits_metadata

def paged_sparse_mqa_logits_metadata(lengths, pages, owners, page_size, blocks, block_size, *, impl="auto"):
    ...
```

## Description

Prepare sparse scoring with request-local block IDs and the original [query rows](prepare_paged_mqa_rows.md). Each row contains `min(B, ceil(length / block_size))` valid, strictly increasing visible IDs followed by padding.

## Parameters and return value

Use tensors on the same Ascend 950 NPU. Use contiguous inputs unless stated otherwise.

| Parameter | Type | Shape | Dtype | Default | Description and constraints |
| --- | --- | --- | --- | --- | --- |
| `lengths` | `torch.Tensor` | `[R, 1]` | `int32` | Required | Causal key counts. Each count must fit in the row’s L pages. |
| `pages` | `torch.Tensor` | `[R, L]` | `int32` | Required | Physical page IDs, L > 0. Rows of a request agree on shared pages. |
| `owners` | `torch.Tensor` | `[R]` | `int32` | Required | Request IDs. Rows of each request must be consecutive. |
| `page_size` | `int` | — | — | Required | Physical slots per page, 64 or 128. |
| `blocks` | `torch.Tensor` | `[R, B]` | `int32` | Required | Output of [prepare_mqa_candidate_blocks](prepare_mqa_candidate_blocks.md). B > 0. `B % (page_size // block_size) == 0` and `B * block_size <= 16384`. |
| `block_size` | `int` | — | — | Required | Number of tokens per block, 8 or 16. |
| `impl` | `str` | — | — | `"auto"` | Keyword-only. `"auto"` selects `"deepgemm"`. |

| Return value | Type | Shape | Dtype | Description and constraints |
| --- | --- | --- | --- | --- |
| `metadata` | `object` | — | — | Opaque input for [paged_sparse_mqa_logits](paged_sparse_mqa_logits.md). Select the same backend for scoring. |

## deepgemm backend

DeepGEMM-Ascend caches gathered keys on the first scoring call. Rebuild the schedule if rows, pages, blocks, key contents or backing storage change.

## torch_native backend

Retains the inputs needed for direct page lookup in the reference scorer.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.indexer import paged_sparse_mqa_logits_metadata

lengths = torch.tensor([[147], [147]], dtype=torch.int32, device="npu")
pages = torch.tensor([[1, 3, 0, 0], [1, 2, 0, 0]], dtype=torch.int32, device="npu")
owners = torch.tensor([0, 1], dtype=torch.int32, device="npu")
blocks = torch.tensor([list(range(15)) + [18]] * 2, dtype=torch.int32, device="npu")
plan = paged_sparse_mqa_logits_metadata(lengths, pages, owners, 128, blocks, 8, impl="auto")
```
