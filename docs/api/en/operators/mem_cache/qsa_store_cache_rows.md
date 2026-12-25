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

The operator writes only to valid slots listed in `slot_mapping`. Slot `0` is valid too. **Use a separate slot for each result you need to keep.**

For example, suppose QSA compresses every 4 tokens into one block. Three requests decode together, and graph replay writes one row per request. The caller allocates slot `33` for A's new block and reserves slot `0` as a dummy slot.

| Request | Total length after this step | Did this step complete a block? | Destination slot |
| --- | --- | --- | --- |
| A | 8 tokens | Yes, block 2 is complete | `33` |
| B | 9 tokens | No, block 3 has only 1 token | `0` |
| C | 10 tokens | No, block 3 has only 2 tokens | `0` |

This gives `slot_mapping = [33, 0, 0]`. B and C can share slot `0` because later steps ignore its contents.

## Parameters and return values

All tensors are on the same NPU.

| Parameter | Type and shape | Meaning and constraints |
| --- | --- | --- |
| `cache` | Tensor [P, S, 1, D] | Writable nonempty cache, P pages of S slots. Strided pages are supported. Triton supports row widths D up to 128. |
| `slot_mapping` | int32/int64 tensor | Flattened in row order. Only dummy slots may receive multiple writes in one call. |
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
