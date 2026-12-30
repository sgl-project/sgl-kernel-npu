# mapped_engram_gather

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Supported | Not supported |
| `torch_native` | Supported | Not supported |

This operator supports A3 (arch22) only: A5 engram offload uses the MemFabric
entry_gather path instead, so on arch35 every implementation reports as
unavailable and the test cases skip automatically.

## Signature

```python
from sgl_kernel_npu.operators.embedding import mapped_engram_gather

def mapped_engram_gather(bases, ids, rows_per_owner, num_rows, dim, group, fp8, *, impl="auto"):
    ...
```

## Description

Gathers engram table rows by address and dequantizes them to bf16. The table
storage is split per owner, each owner contributing one base address, so a
lookup touches only the region owning the hit id; `bases` may therefore point
into MemFabric-mapped host memory. Each table row holds `dim` payload bytes
(INT8 or E4M3FN) followed by `dim // group` E8M0 scale bytes:

- E4M3FN is decoded bit-exactly (covering subnormals and the NaN encodings);
  E8M0 scale byte 0 encodes 2**-126 and byte 255 encodes NaN.
- Dequantization runs in FP32 and rounds once to bf16.
- Ids outside `[0, num_rows)` produce zero rows.
- `bases` accepts two forms: an int64 tensor of per-owner base addresses
  (`triton` only; the mapped-host contract), or the uint8 table storage
  `[num_owners, rows_per_owner, dim + dim // group]` (both implementations).

## Parameters and return value

| Parameter | Type | Shape / dtype | Default | Description and constraints |
| --- | --- | --- | --- | --- |
| `bases` | `torch.Tensor` | `[num_owners]` int64 addresses, or `[num_owners, rows_per_owner, dim + dim // group]` uint8 | Required | On the ids device; the address form is `triton` only. |
| `ids` | `torch.Tensor` | `[T, C]`, `torch.int32`/`torch.int64` | Required | On an NPU; non-contiguous strides are supported. |
| `rows_per_owner` | `int` | - | Required | Table rows per owner region, >= 1. |
| `num_rows` | `int` | - | Required | Valid table rows, >= 0. |
| `dim` | `int` | - | Required | Payload width in bytes, a power of two. |
| `group` | `int` | - | Required | Scale block size; must divide `dim`. |
| `fp8` | `bool` | - | Required | True decodes E4M3FN, False decodes INT8. |
| `impl` | `str` | - | `"auto"` | `"auto"`, `"triton"`, or `"torch_native"`. |

| Return value | Type | Shape / dtype | Description |
| --- | --- | --- | --- |
| `rows` | `torch.Tensor` | `[*ids.shape, dim]`, `torch.bfloat16` | Newly allocated on the device of ids. |

## triton backend

One kernel processes row by row: read the id, locate the owner address, load
and decode payload and scale bytes. Requires `dim` to be a power of two,
`group` to divide `dim`, and `bases` to cover
`ceil(num_rows / rows_per_owner)` owners.

## torch_native backend

Requires the uint8 storage form of `bases`: rows are collected with torch
advanced indexing and decoded bit-exactly (E4M3FN via the same integer bit
decode as the kernel, without FP8 dtype conversion); the address form is not
available.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.embedding import mapped_engram_gather

table = torch.randint(0, 256, (4, 250, 66), dtype=torch.uint8, device="npu")
ids = torch.randint(0, 1000, (2, 4), dtype=torch.int64, device="npu")
rows = mapped_engram_gather(table, ids, 250, 1000, 64, 32, fp8=True)
```
