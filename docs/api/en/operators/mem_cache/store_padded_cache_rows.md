# store_padded_cache_rows

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Supported | Not verified |
| `torch_native` | Supported | Not verified |

## Signature

```python
from sgl_kernel_npu.operators.mem_cache import store_padded_cache_rows

store_padded_cache_rows(cache, slots, rows, *, impl="auto")
```

## Description

Write one BF16 row per positive slot in a single cache. Nonpositive slots are padding. If any token is padding, clear only row zero. Otherwise preserve row zero. This is not a quantized cache update and does not write scales. Unlike `qsa_store_cache_rows`, slot zero cannot hold live data.

## Parameters and return values

All tensors must be on the same device. The cache must not overlap the input data.

| Parameter | Type and shape | Meaning |
| --- | --- | --- |
| `cache` | BF16 `[capacity, width]` | Contiguous writable matrix, capacity at least one, width 1 to 1024. |
| `slots` | int32 or int64 `[tokens]` | Contiguous indices. Positive indices must be unique and below capacity. Slot values are a caller precondition, not checked on the host. |
| `rows` | BF16 `[tokens, width]` | Source with unit inner stride. Row padding is allowed. |
| `impl` | str | `auto` selects `triton`. Use `torch_native` for the reference. |

Returns `None` and updates `cache` in place. Empty inputs leave it unchanged.

## triton backend

Scatters live rows directly with 64-bit destination offsets. One program checks for padding and owns the zero row, including when many tokens are padding.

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
