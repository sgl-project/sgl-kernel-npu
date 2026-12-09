# qsa_compress_group_slots

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Supported | Unverified |
| `torch_native` | Supported | Unverified |

## Signature

```python
from sgl_kernel_npu.operators.indexer import qsa_compress_group_slots

qsa_compress_group_slots(keys, positions, groups, *, impl="auto")
```

The default, `auto`, selects `triton`.

## Description

For each group of four cache slots, return the mean of the four keys and the three position coordinates of the first slot. Slot IDs may refer to nonadjacent rows.

## Parameters and return values

All tensors are on the same NPU.

| Parameter | Type and shape | Meaning and constraints |
| --- | --- | --- |
| `keys` | BF16 [S, 128] / [S, 1, 128] | S cached keys with one head. |
| `positions` | int64 [S, 3] | Three position coordinates per slot. |
| `groups` | int32/int64 [G, 4] | Four slot IDs in [0, S) per output key, in token order. |
| `impl` | str | Keyword-only, one of `"auto"`, `"triton"`, `"torch_native"`. |

| Return value | Meaning |
| --- | --- |
| BF16 [G, 1, 128] | One key per group, accumulated in FP32 and divided by four. |
| int64 [G, 3] | positions[groups[:, 0]]. |

## triton backend

Reads the indicated slots using the input strides.

## torch_native backend

Gathers the four keys before averaging.

## Example

```python
import torch
from sgl_kernel_npu.operators.indexer import qsa_compress_group_slots

keys = torch.randn(8, 1, 128, device="npu", dtype=torch.bfloat16)
positions = torch.arange(24, device="npu").reshape(8, 3)
slots = torch.tensor([[5, 0, 2, 7]], device="npu")
pooled, first = qsa_compress_group_slots(keys, positions, slots)
assert first.tolist() == [[15, 16, 17]]
```
