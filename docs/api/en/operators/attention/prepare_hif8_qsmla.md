# prepare_hif8_qsmla

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| triton | Unverified | Supported |
| torch_native | Unverified | Supported |

## Signature

`auto` selects `triton`.

```python
from sgl_kernel_npu.operators.attention import prepare_hif8_qsmla

def prepare_hif8_qsmla(
    indices, query_ends, cu_q, used_q, lengths, empty_rows, *, impl="auto",
): ...
```

## Description

Prepare fixed-width decode or MTP batches. All tensors must be contiguous on one NPU. T is a positive multiple of B.

## Parameters

| Parameter | Type and shape | Description |
| --- | --- | --- |
| `indices` | int32 [T, 1, K] | KPool indices, 1 ≤ K ≤ 4096. Negative entries are padding. |
| `query_ends` | int32/int64 [B] | Cumulative live query lengths. |
| `cu_q` | int32 [B+1] | Output offsets with step T/B, including padding. |
| `used_q` | int32 [B] | Output live query lengths. |
| `lengths` | int32 [T, 1] | Output count of valid keys per row, zero for padded rows. |
| `empty_rows` | bool [T, 1, 1] | True for rows with no valid keys. |

## Return value

| Name | Description |
| --- | --- |
| `None` | Writes the four output buffers in place. |

## triton

Fuses offsets, counts and empty-row flags in one launch.

## torch_native

Computes the same outputs with PyTorch for testing.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.attention import prepare_hif8_qsmla

with torch.device("npu"):
    ids = torch.tensor([[[0, 1, -1]], [[0, -1, -1]]], dtype=torch.int32)
    ends = torch.tensor([1, 1], dtype=torch.int64)
    cu = torch.empty(3, dtype=torch.int32)
    used = torch.empty(2, dtype=torch.int32)
    lengths = torch.empty((2, 1), dtype=torch.int32)
    empty = torch.empty((2, 1, 1), dtype=torch.bool)
    prepare_hif8_qsmla(ids, ends, cu, used, lengths, empty, impl="auto")
    assert lengths.tolist() == [[2], [0]]
```
