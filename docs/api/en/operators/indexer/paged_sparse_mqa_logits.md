# paged_sparse_mqa_logits

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `deepgemm` | Unsupported | Supported |
| `torch_native` | Unsupported | Supported |

## Signature

```python
from sgl_kernel_npu.operators.indexer import paged_sparse_mqa_logits

def paged_sparse_mqa_logits(q, scales, weights, cache, metadata, *, impl="auto"):
    ...
```

## Description

Compute `sum_h weights[r,h] * max(0, dot(Q[r,h], K[t]))` after MXFP4 dequantization. Columns follow the selected blocks in compact order. A compact column j denotes token `blocks[r, j // block_size] * block_size + j % block_size`.

## Parameters and return value

Use tensors on the same Ascend 950 NPU. Use contiguous inputs unless stated otherwise.

| Parameter | Type | Shape | Dtype | Default | Description and constraints |
| --- | --- | --- | --- | --- | --- |
| `q` | `torch.Tensor` | `[R, H, 64]` | `uint8` | Required | Packed E2M1 queries, 128 values per head. DeepSeek V4.1 uses H = 32. |
| `scales` | `torch.Tensor` | `[R, H, 2, 2]` | `uint8` | Required | Four E8M0 exponents per head, one per group of 32 values. |
| `weights` | `torch.Tensor` | `[R, H]` | `bfloat16` | Required | Use `native_weights=True` with [fused_index_qw](fused_index_qw.md). |
| `cache` | `torch.Tensor` | `[P, S * 68]` | `uint8` | Required | Each physical page stores S packed keys followed by S scale vectors. S is 128 for C1 or 64 for C2. Referenced page IDs must be in `[0, P)`. |
| `metadata` | `object` | — | — | Required | Output of [paged_sparse_mqa_logits_metadata](paged_sparse_mqa_logits_metadata.md) from the same backend. Match S to page_size. `B % (page_size // block_size) == 0` and `B * block_size <= 16384`. |
| `impl` | `str` | — | — | `"auto"` | Keyword-only. `"auto"` selects `"deepgemm"`. |

| Return value | Type | Shape | Dtype | Description and constraints |
| --- | --- | --- | --- | --- |
| `scores` | `torch.Tensor` | `[R, B * block_size]` | `bfloat16` | Only the compact prefix is valid. The final block may be partial. |

## deepgemm backend

Reuse a DeepGEMM-Ascend schedule only for the same K snapshot. Pass compact lengths to [indexer_topk](indexer_topk.md), then convert selected columns with [restore_mqa_indices](restore_mqa_indices.md).

## torch_native backend

Reads the referenced physical pages and computes scores on CPU with BF16 rounding after the dot products and each head accumulation. Use outside graph capture.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.indexer import paged_sparse_mqa_logits_metadata, paged_sparse_mqa_logits

lengths = torch.tensor([[147], [147]], dtype=torch.int32, device="npu")
pages = torch.tensor([[1, 3, 0, 0], [1, 2, 0, 0]], dtype=torch.int32, device="npu")
owners = torch.tensor([0, 1], dtype=torch.int32, device="npu")
blocks = torch.tensor([list(range(15)) + [18]] * 2, dtype=torch.int32, device="npu")
plan = paged_sparse_mqa_logits_metadata(lengths, pages, owners, 128, blocks, 8)
cache = torch.full((4, 128 * 68), 0x22, dtype=torch.uint8, device="npu")
cache[:, 128 * 64:] = 127
q = torch.full((2, 32, 64), 0x22, dtype=torch.uint8, device="npu")
scales = torch.full((2, 32, 2, 2), 127, dtype=torch.uint8, device="npu")
weights = torch.ones((2, 32), dtype=torch.bfloat16, device="npu")
scores = paged_sparse_mqa_logits(q, scales, weights, cache, plan, impl="auto")
assert scores.shape == (2, 128)
visible = scores[:, :123]
```
