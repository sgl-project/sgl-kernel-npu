# prepare_paged_mqa_rows

为解码和投机验证展开逐行可见长度、请求编号和物理页表。输入为连续的 INT32 或 INT64 最终 KV 长度 [B]、从零开始的查询累积偏移 [B+1] 和允许跨步的整数页表 [B,P]。空请求对应重复偏移。
给定查询行数 R 和压缩比 1 或 2，返回 INT32 长度 [R,1]、请求编号 [R] 和页表 [R,P]。每行只计入已完成的压缩组。最后一个偏移之后的填充行编号为 B，长度和页表均为零。

适用于 Ascend 950（arch35）。所有输入位于同一张 NPU。默认 `impl="auto"` 使用 Triton，`impl="torch_native"` 用于精度对照。

```python
from sgl_kernel_npu.operators.indexer import prepare_paged_mqa_rows

lengths, owners, pages = prepare_paged_mqa_rows(final_lens, cu_query_lens, page_table, rows, compress_ratio)
```
