# qsa_sort_count_groups

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Supported | Unverified |
| `torch_native` | Supported | Unverified |

## Signature

```python
from sgl_kernel_npu.operators.attention import qsa_sort_count_groups

qsa_sort_count_groups(indices, *, impl="auto")
```

The default, `auto`, selects `triton`.

## Description

Prepare each query's 512 block IDs for sparse attention. Sort valid IDs in ascending order, return their count, and fill remaining columns with 16777215. Duplicate IDs count separately.

## Parameters and return values

All tensors are on the same NPU.

| Parameter | Type and shape | Meaning and constraints |
| --- | --- | --- |
| `indices` | int32 [T, 512] | Contiguous. Negative IDs denote padding. For GBSA, supply distinct valid IDs below 16777215. |
| `impl` | str | Keyword-only, one of `"auto"`, `"triton"`, `"torch_native"`. |

| Return value | Meaning |
| --- | --- |
| int32 [1, T, 512] | Sorted and padded IDs with a leading singleton head dimension. |
| int32 [1, T] | Number of nonnegative input IDs per query. |

## triton backend

Sorts the IDs and counts valid entries in one launch.

## torch_native backend

Uses PyTorch sort and an integer reduction.

## Example

```python
import torch
from sgl_kernel_npu.operators.attention import qsa_sort_count_groups

ids = torch.full((1, 512), -1, device="npu", dtype=torch.int32)
ids[0, :2] = ids.new_tensor([8, 2])
blocks, counts = qsa_sort_count_groups(ids)
assert blocks[0, 0, :3].tolist() == [2, 8, 16777215]
assert counts.item() == 2
```
