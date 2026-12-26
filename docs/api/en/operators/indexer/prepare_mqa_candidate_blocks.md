# prepare_mqa_candidate_blocks

Supply sorted logical block IDs [R,C] with C > 0, valid counts [R] and contiguous causal lengths [R] in tokens. Inputs are INT32. Only the first count entries of each row are valid. Each ID denotes a visible block of 8 or 16 tokens.
Returns contiguous, INT32_MAX-padded blocks [R,C] and visible token counts [R] in compact order. The last visible block may be partial.

Ascend 950 (arch35). Place all inputs on the same NPU. Use `impl="auto"` for Triton or `impl="torch_native"` for the reference.

```python
from sgl_kernel_npu.operators.indexer import prepare_mqa_candidate_blocks

blocks, compact_lens = prepare_mqa_candidate_blocks(candidates, counts, lengths, block_size)
```
