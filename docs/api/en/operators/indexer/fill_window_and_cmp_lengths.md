# fill_window_and_cmp_lengths

## Hardware support

| Implementation | arch22 | arch35 (Ascend 950) |
| --- | --- | --- |
| `triton` | Unsupported | Registered, device validation pending |
| `torch_native` | Unsupported | Registered, device validation pending |

## Function signature

The default `impl="auto"` selects `triton`. There is no automatic fallback to `torch_native`.

```python
from sgl_kernel_npu.operators.indexer import fill_window_and_cmp_lengths

def fill_window_and_cmp_lengths(
    *,
    positions,
    win_indices,
    win_lengths,
    index_topk,
    live_mask=None,
    floor=None,
    cmp_c1=None,
    cmp_c2=None,
    emit_unclamped=False,
    impl="auto",
):
    ...
```

## Operation

Prepare DeepSeek V4.1 prefill metadata. For each position `p`, set `end = max(p + 1, 0)` and `start = max(0, end - W, floor)`, using zero for an omitted floor. Write the ascending indices in `[start, end)`, then pad on the right with `-1`. The length is `max(end - start, 0)`.

For each requested ratio `r` in `{1, 2}`, compute `raw[r] = end // r` and write `min(raw[r], index_topk)`. The window floor does not affect compression. Inactive rows have all indices set to `-1` and all output buffer lengths set to zero. Returned raw lengths ignore both the mask and the cap.

## Parameters and return value

Keep all tensors on the same NPU. Output buffers must be disjoint from inputs and from each other. `T=0` is allowed.

| Parameter | Type and shape | Default | Description and constraints |
| --- | --- | --- | --- |
| `positions` | int32 / int64 `[T]` | Required | Zero-based positions. Negative positions are empty. `p+1` must fit in int32. |
| `win_indices` | int32 `[T, 1, W]` | Required | Contiguous window indices, `1 <= W <= 1024`. |
| `win_lengths` | int32 `[T, 1]` | Required | Contiguous count of valid window indices. |
| `index_topk` | `int` | Required | Nonnegative int32 limit on compressed lengths. |
| `live_mask` | bool `[T]` or `None` | `None` | True for active rows. Omit to activate all rows. |
| `floor` | int32 / int64 `[T]` or `None` | `None` | Minimum window start per row. |
| `cmp_c1` | int32 `[T, 1]` or `None` | `None` | Contiguous ratio-1 destination. Omit to skip. |
| `cmp_c2` | int32 `[T, 1]` or `None` | `None` | Contiguous ratio-2 destination. Omit to skip. |
| `emit_unclamped` | `bool` | `False` | Return raw lengths for supplied ratio buffers. |
| `impl` | `str` | `"auto"` | Keyword only. Choose `"auto"`, `"triton"` or `"torch_native"`. |

| Return value | Type | Description |
| --- | --- | --- |
| `raw` | `dict[int, torch.Tensor]` | Empty by default. When requested, maps each supplied ratio to an int32 `[T]` tensor on the same NPU. All supplied output buffers are updated in place. |

## triton backend

Reads contiguous copies of strided position, mask and floor inputs when needed. Rounds the tile width up to a power of two of at least 16 and adjusts the row count to keep at most 4096 elements per padded tile. Empty batches launch no kernel.

## torch_native backend

Builds window indices by broadcasting PyTorch tensors and computes each ratio independently. Use this backend to check both the output buffers and the returned dictionary.

## Example

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.indexer import fill_window_and_cmp_lengths

positions = torch.tensor([1, 5, 8], dtype=torch.int64, device="npu")
live = torch.tensor([True, True, False], device="npu")
indices = torch.empty((3, 1, 3), dtype=torch.int32, device="npu")
lengths = torch.empty((3, 1), dtype=torch.int32, device="npu")
c2 = torch.empty_like(lengths)
raw = fill_window_and_cmp_lengths(
    positions=positions, live_mask=live, win_indices=indices, win_lengths=lengths,
    cmp_c2=c2, index_topk=2, emit_unclamped=True, impl="auto",
)
assert indices[:, 0].tolist() == [[0, 1, -1], [3, 4, 5], [-1, -1, -1]]
assert lengths.flatten().tolist() == [2, 3, 0]
assert c2.flatten().tolist() == [1, 2, 0]
assert raw[2].tolist() == [1, 3, 4]
```
