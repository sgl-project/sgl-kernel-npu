# paged_sparse_mqa_logits_metadata

Prepare sparse scoring on Ascend 950 (ARCH35) using the original contiguous INT32 lengths `[R,1]`, pages `[R,L]` and owners `[R]` from the [dense path](paged_mqa_logits_metadata.md). Pass the number of keys per page and the sorted INT32 blocks `[R,B]` from [prepare_mqa_candidate_blocks](prepare_mqa_candidate_blocks.md). Each row must have exactly `min(B, ceil(length / block_size))` valid, unique, increasing block IDs followed by padding.

The first [sparse scoring call](paged_sparse_mqa_logits.md) caches gathered keys. Regenerate this schedule for new rows, blocks or K contents, including changes of the backing buffer.

The default `impl="auto"` uses the installed DeepGEMM-Ascend package (`impl="deepgemm"`). Use `impl="torch_native"` for reference checks only.

```python
from sgl_kernel_npu.operators.indexer import paged_sparse_mqa_logits_metadata

plan = paged_sparse_mqa_logits_metadata(lengths, pages, owners, page_size, blocks, block_size)
```
