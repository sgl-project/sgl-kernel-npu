# store_padded_cache_rows

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Supported | Not verified |
| `torch_native` | Supported | Not verified |

## Signature

```python
from sgl_kernel_npu.operators.mem_cache import store_padded_cache_rows

store_padded_cache_rows(cache, slots, rows, *, paired_cache=None, impl="auto")
```

## Description

Write one BF16 row per positive slot. Nonpositive slots are padding. If any token is padding, clear only row zero of the base cache. Otherwise preserve row zero. This is not a quantized cache update and does not write scales. Unlike `qsa_store_cache_rows`, slot zero cannot hold live data.

With `paired_cache`, each changed slot `s` also updates rows `2*s` and `2*s+1` in the second cache. Padding clears its first two rows. The operator does not initialize or repair untouched slots. The caller must keep both caches consistent across all writes, imports and resets. Neither cache is synchronized with readers on other streams.

## Parameters and return values

All tensors must be on the same device. The cache must not overlap the input data.

| Parameter | Type and shape | Meaning |
| --- | --- | --- |
| `cache` | BF16 `[capacity, width]` | Contiguous writable matrix, capacity at least one, width 1 to 1024. |
| `slots` | int32 or int64 `[tokens]` | Contiguous indices. Positive indices must be unique and below capacity. Slot values are a caller precondition, not checked on the host. |
| `rows` | BF16 `[tokens, width]` | Source with unit inner stride. Row padding is allowed. |
| `paired_cache` | Optional BF16 `[2 * capacity, width]` | Contiguous writable matrix on the same device with separate storage from all other arguments. |
| `impl` | str | `auto` selects `triton`. Use `torch_native` for the reference. |

Returns `None` and updates the supplied caches in place. Empty inputs leave both unchanged.

## triton backend

Scatters live rows directly with 64-bit destination offsets. One program checks for padding and owns all reserved rows. The paired variant reuses the same source load for all three writes.

## torch_native backend

Masks padding values to zero and uses `index_copy_` with nonnegative indices.

## Example

```python
import torch
from sgl_kernel_npu.operators.mem_cache import store_padded_cache_rows

cache = torch.full((8, 128), -1, dtype=torch.bfloat16, device="npu")
slots = torch.tensor([5, 0, -1], device=cache.device)
store_padded_cache_rows(cache, slots, cache.new_ones((3, 128)))
assert cache[5, 0].item() == 1 and cache[0, 0].item() == 0
```
