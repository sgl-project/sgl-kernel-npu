# unpack_indexer_topk

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Supported | Not verified |
| `torch_native` | Supported | Not verified |

## Signature

```python
from sgl_kernel_npu.operators.indexer import unpack_indexer_topk

unpack_indexer_topk(selected, scores, logical, used, *, impl="auto")
```

## Description

Recover the top 512 distinct logical tokens from 1024 scored offsets into a duplicated-key table. Each token has two adjacent, equally scored copies. The selector can return unordered slots or only one copy of a token tied at the cutoff. Filtering even offsets alone is not sufficient. Rank by score before removing duplicates; keep the first occurrence of each valid token. The output cannot recover any token for which the selector returned neither copy.

## Parameters and return values

All inputs must be contiguous on one device. Supply `logical` and `used` from the same [compact_indexer_pages](compact_indexer_pages.md) result as the table used for scoring.

| Parameter | Type and shape | Meaning |
| --- | --- | --- |
| `selected` | int32 `[rows, 1, 1024]` | Offsets in duplicated rows, not physical addresses. |
| `scores` | FP32 `[rows, 1, 1024]` | Corresponding scores. Valid slots must have finite scores. |
| `logical` | int32 `[rows, 2048]` | Logical eight-key block IDs, unique in the active prefix. |
| `used` | int32 `[rows]` | Valid duplicated row counts, **not** clamped launch lengths. |
| `impl` | str | `auto` selects `triton`; `torch_native` selects the reference. |

Returns int32 `[rows, 512]` logical IDs in descending score order with `-1` padding. Equal scores need not have a particular order. Inputs are not modified.

## triton backend

Compute a score permutation with device `argsort`, then use one Triton kernel to group offsets by token, select the best ranks and translate them through the logical block table.

## torch_native backend

Use stable sorting and scatter to identify the highest scoring copy of each key, followed by a gather for logical IDs.

## Example

```python
import torch
from sgl_kernel_npu.operators.indexer import unpack_indexer_topk

selected = torch.full((1, 1, 1024), -1, dtype=torch.int32, device="npu")
selected[0, 0, :3] = selected.new_tensor([3, 1, 0])
scores = torch.zeros_like(selected, dtype=torch.float32)
scores[0, 0, :3] = scores.new_tensor([1, 2, 2])
logical = selected.new_zeros((1, 2048))
logical[0, 0] = 7
result = unpack_indexer_topk(selected, scores, logical, selected.new_tensor([4]))
assert result[0, :3].tolist() == [56, 57, -1]
```
