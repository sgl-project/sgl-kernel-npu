# paged_sparse_mqa_logits

Compute sparse MXFP4 scores on Ascend 950 (ARCH35) using the [dense input layout](paged_mqa_logits.md) and [sparse metadata](paged_sparse_mqa_logits_metadata.md). The cache page size must match the schedule. A schedule can reuse keys across queries with different Q and weights only for the same K snapshot.

Returns BF16 `[R,B*block_size]` in compact candidate order. Pass compact lengths to [indexer_topk](indexer_topk.md), then convert its column IDs to logical tokens with [restore_mqa_indices](restore_mqa_indices.md).

The default `impl="auto"` uses the installed DeepGEMM-Ascend package (`impl="deepgemm"`). Use `impl="torch_native"` for reference checks only.

```python
from sgl_kernel_npu.operators.indexer import paged_sparse_mqa_logits

scores = paged_sparse_mqa_logits(q, scales, weights, cache, plan)
```
