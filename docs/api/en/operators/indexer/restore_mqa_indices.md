# restore_mqa_indices

Convert INT32 indices [R,K] from compact scores to logical token positions in place. Columns must be contiguous and rows must not overlap.
Supply contiguous logical blocks [R,C] from prepare_mqa_candidate_blocks, with C > 0, and block size 8 or 16.
Returns the input tensor. Negative, out-of-range or padded selections become -1. For block size 8 and block IDs [2,5,9], compact ID 10 becomes 42.

Ascend 950 (arch35). Place all inputs on the same NPU. Use `impl="auto"` to select TileLang when TileLang-Ascend is available with 8-element aligned row strides and `C <= 4096` (falling back to Triton otherwise), `impl="tilelang"` or `impl="triton"` for a specific backend, or `impl="torch_native"` for the reference.

```python
from sgl_kernel_npu.operators.indexer import restore_mqa_indices

restore_mqa_indices(indices, blocks, block_size)
```
