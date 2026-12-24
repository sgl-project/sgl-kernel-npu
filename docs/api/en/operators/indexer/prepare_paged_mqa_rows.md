# prepare_paged_mqa_rows

Expand final KV lengths into causal lengths, request IDs and per-query page tables for decode and speculative verification.
Use contiguous INT32 or INT64 final lengths [B], query offsets [B+1] starting at zero and an integer page table [B,P] with arbitrary strides. Empty requests repeat an offset.
For R query rows and compression ratio 1 or 2, returns INT32 lengths [R,1], owners [R] and pages [R,P].
Count only complete compressed groups visible to each query. Extra rows after the last offset have owner B, length zero and zero pages.

Ascend 950 (arch35). Place all inputs on the same NPU. Use `impl="auto"` for Triton or `impl="torch_native"` for the reference.

```python
from sgl_kernel_npu.operators.indexer import prepare_paged_mqa_rows

lengths, owners, pages = prepare_paged_mqa_rows(final_lens, cu_query_lens, page_table, rows, compress_ratio)
```
