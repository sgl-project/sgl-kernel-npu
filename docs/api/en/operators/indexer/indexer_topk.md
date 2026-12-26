# indexer_topk

Select the highest scores among the first `lengths[r]` columns of each BF16 row on Ascend 950 (ARCH35). Input `[R,W]` must have contiguous columns and row strides satisfying DeepSelect alignment. Use contiguous INT32 lengths `[R]` between zero and W, and a positive k.

Returns INT32 `[R,k]` in ascending column order, with trailing -1 for missing entries even when k exceeds W. Any tied ID at the selection boundary is valid. Use compact lengths for sparse scores.

The default `impl="auto"` uses the installed DeepSelect package (`impl="deepselect"`). Use `impl="torch_native"` for reference checks only.

```python
from sgl_kernel_npu.operators.indexer import indexer_topk

indices = indexer_topk(scores, lengths.view(-1), k)
```
