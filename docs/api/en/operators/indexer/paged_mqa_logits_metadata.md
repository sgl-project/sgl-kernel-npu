# paged_mqa_logits_metadata

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `deepgemm` | Unsupported | Supported |
| `torch_native` | Unsupported | Supported |

## Signature

```python
from sgl_kernel_npu.operators.indexer import paged_mqa_logits_metadata

def paged_mqa_logits_metadata(lengths, pages, owners, num_heads, *, impl="auto"):
    ...
```

## Description

Build a dense schedule from [prepare_paged_mqa_rows](prepare_paged_mqa_rows.md). The operator takes pages before owners. Reuse the result only while the row mapping, lengths and head count are unchanged.

## Parameters and return value

Use tensors on the same Ascend 950 NPU. Use contiguous inputs unless stated otherwise.

| Parameter | Type | Shape | Dtype | Default | Description and constraints |
| --- | --- | --- | --- | --- | --- |
| `lengths` | `torch.Tensor` | `[R, 1]` | `int32` | Required | Causal key counts. Each count must fit in the row’s L pages. |
| `pages` | `torch.Tensor` | `[R, L]` | `int32` | Required | Physical page IDs, L > 0. Rows of a request agree on shared pages. |
| `owners` | `torch.Tensor` | `[R]` | `int32` | Required | Request IDs. Rows of each request must be consecutive. |
| `num_heads` | `int` | — | — | Required | Query head count H, 32 for DeepSeek V4.1. |
| `impl` | `str` | — | — | `"auto"` | Keyword-only. `"auto"` selects `"deepgemm"`. |

| Return value | Type | Shape | Dtype | Description and constraints |
| --- | --- | --- | --- | --- |
| `metadata` | `object` | — | — | Opaque input for [paged_mqa_logits](paged_mqa_logits.md). Select the same backend for scoring. |

## deepgemm backend

DeepGEMM-Ascend uses lengths, head count and owners to schedule work. Keep the source tensors alive and unchanged during reuse.

## torch_native backend

Retains the inputs needed for direct page lookup in the reference scorer.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.indexer import paged_mqa_logits_metadata

lengths = torch.tensor([[147], [147]], dtype=torch.int32, device="npu")
pages = torch.tensor([[1, 3, 0, 0], [1, 2, 0, 0]], dtype=torch.int32, device="npu")
owners = torch.tensor([0, 1], dtype=torch.int32, device="npu")
plan = paged_mqa_logits_metadata(lengths, pages, owners, 32, impl="auto")
```
