# paged_mqa_logits

Compute dense MXFP4 index scores on Ascend 950 (ARCH35). Pass the packed UINT8 query `[R,H,64]`, UINT8 E8M0 scales `[R,H,2,2]` and BF16 weights `[R,H]` from [fused_index_qw](fused_index_qw.md) with `native_weights=True`. Each UINT8 cache row `[S*68]` stores all S keys followed by all S scales. S is 128 for C1 and 64 for C2. Every physical page ID used must be in bounds.

Use [paged_mqa_logits_metadata](paged_mqa_logits_metadata.md) to prepare the schedule. The BF16 result has shape `[R,L*S]` for L page columns. Only the first `lengths[r]` scores in each row are valid.

The default `impl="auto"` uses the installed DeepGEMM-Ascend package (`impl="deepgemm"`). Use `impl="torch_native"` for reference checks only.

```python
from sgl_kernel_npu.operators.indexer import paged_mqa_logits

scores = paged_mqa_logits(q, scales, weights, cache, plan)
```
