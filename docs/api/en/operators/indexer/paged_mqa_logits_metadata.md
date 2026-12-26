# paged_mqa_logits_metadata

Prepare an opaque dense schedule for Ascend 950 (ARCH35). Use the contiguous INT32 tensors returned by [prepare_paged_mqa_rows](prepare_paged_mqa_rows.md). They contain causal lengths `[R,1]`, physical page IDs `[R,L]` and request owners `[R]`. Rows belonging to one request must be consecutive and agree on referenced pages. Each length must fit the row's page table.

Pass the actual query head count (32 for DeepSeek V4.1). Share the schedule only while the row mapping, lengths and head count remain valid. Use the same backend for preparation and [scoring](paged_mqa_logits.md).

The default `impl="auto"` uses the installed DeepGEMM-Ascend package (`impl="deepgemm"`). Use `impl="torch_native"` for reference checks only.

```python
from sgl_kernel_npu.operators.indexer import paged_mqa_logits_metadata

plan = paged_mqa_logits_metadata(lengths, pages, owners, q.size(1))
```
