# qsa_store_cache_rows

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Supported | Supported |
| `torch_native` | Supported | Supported |

## Signature

```python
from sgl_kernel_npu.operators.mem_cache import qsa_store_cache_rows

qsa_store_cache_rows(cache, slot_mapping, rows, *, impl="auto")
```

The default, `auto`, selects `triton`.

## Description

Write row i to cache[s // S, s % S, 0] where s is its flattened slot ID. Pair rows and slots up to the shorter length. Skip negative or out-of-capacity IDs and preserve all other cache entries.

## Parameters and return values

All tensors are on the same NPU.

| Parameter | Type and shape | Meaning and constraints |
| --- | --- | --- |
| `cache` | Tensor [P, S, 1, D] | Writable nonempty cache, P pages of S slots. Strided pages are supported. Triton supports row widths D up to 128. |
| `slot_mapping` | int32/int64 tensor | Flattened in row order. Valid destinations must be unique. |
| `rows` | Tensor [N, D] / [N, 1, D] | Same dtype as cache, e.g. BF16 keys of width 128 or int64 coordinates of width 3. |
| `impl` | str | Keyword-only, one of `"auto"`, `"triton"`, `"torch_native"`. |

| Return value | Meaning |
| --- | --- |
| None | Writes to cache in place. |

## triton backend

Uses the destination page, slot and feature strides when writing rows.

## torch_native backend

Uses PyTorch indexed assignment for valid slots.

## Example

```python
import torch
from sgl_kernel_npu.operators.mem_cache import qsa_store_cache_rows

cache = torch.zeros(2, 4, 1, 128, device="npu", dtype=torch.bfloat16)
slots = torch.tensor([5, -1], device=cache.device)
rows = cache.new_ones((2, 128))
qsa_store_cache_rows(cache, slots, rows)
assert cache[1, 1, 0, 0].item() == 1
```
