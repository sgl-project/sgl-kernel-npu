# prepare_mqa_candidate_blocks

输入为按逻辑编号升序排列的候选块 [R,C]、有效块数 [R] 和连续的可见 token 数 [R]，均为 INT32，C 大于零。每行前 count 项为有效可见块，块大小为 8 或 16。
返回以 INT32_MAX 补齐的连续候选块 [R,C] 和紧凑排列下的有效 token 数 [R]。最后一个可见块允许未填满。

适用于 Ascend 950（arch35）。所有输入位于同一张 NPU。默认 `impl="auto"` 使用 Triton，`impl="torch_native"` 用于精度对照。

```python
from sgl_kernel_npu.operators.indexer import prepare_mqa_candidate_blocks

blocks, compact_lens = prepare_mqa_candidate_blocks(candidates, counts, lengths, block_size)
```
