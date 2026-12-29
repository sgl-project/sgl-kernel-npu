# fill_window_and_cmp_lengths

On Ascend 950 (ARCH35), `impl="auto"` selects `triton`. Use `impl="torch_native"` for comparison. Keep tensors on one NPU and use separate output buffers.

```python
from sgl_kernel_npu.operators.indexer import fill_window_and_cmp_lengths

fill_window_and_cmp_lengths(
    positions=positions, live_mask=live_mask, win_indices=win_indices,
    win_lengths=win_lengths, cmp_c1=c1, cmp_c2=c2, index_topk=2048,
)
```

Prepare sliding windows and compressed lengths for DeepSeek V4.1 prefill.
For position p, write the last W positions through p in ascending order,
respecting the optional floor. Pad on the right with −1. Compression ratio r
uses min((p+1)//r, index_topk), independently of the window floor.
Inactive rows have zero lengths and all indices set to −1.

| Argument | Contract |
| --- | --- |
| positions | int32 or int64 [T], zero-based positions with p+1 fitting int32 |
| win_indices | Contiguous int32 [T, 1, W], 1 ≤ W ≤ 1024 |
| win_lengths | Contiguous int32 [T, 1] |
| index_topk | Nonnegative int32 limit |
| live_mask | Optional bool [T], defaults to all active |
| floor | Optional int32 or int64 [T] minimum starts |
| cmp_c1, cmp_c2 | Optional contiguous int32 [T, 1] destinations for ratios 1 and 2 |
| emit_unclamped | Defaults to `False`. Set to `True` to return raw lengths |

Writes the supplied outputs in place. Returns an empty dictionary by default.
When requested, returns unmasked, uncapped int32 [T] lengths keyed by each supplied ratio.
