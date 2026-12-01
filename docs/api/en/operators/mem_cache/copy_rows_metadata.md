# copy_rows_metadata

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Supported | Supported |
| `torch_native` | Supported | Supported |

All six operator tests passed on Ascend A3 (`Ascend910_9362`) and Ascend 950DT (`Ascend950DT_9572`) with CANN 9.2.0 B050. They compare CKV and KPE source and destination byte addresses, lengths, and descriptor counts between Triton and `torch_native` for 0, 31, 32, 33, 64, and 65 rows. The nonempty cases also check Triton graph replay after row indices and validity masks change. A2 remains unverified.

## Signature

```python
from sgl_kernel_npu.operators.mem_cache import copy_rows_metadata

copy_rows_metadata(
    sources, destinations, source_rows, destination_rows, valid, *, impl="auto",
)
```

## Description

Build CKV and KPE byte descriptors for a separate copy operation. Each component contributes N descriptors in input-row order. The operator reads each component's base pointer and row width.

## Parameters

| Parameter | Type and shape | Meaning |
| --- | --- | --- |
| `sources`, `destinations` | pair of tensors | CKV and KPE storage with contiguous rows and matching source/destination byte widths. Keep their backing allocations alive until the copy completes. |
| `source_rows`, `destination_rows` | int32/int64 [N] | Logical row indices. Live indices must be within the corresponding backing allocation. |
| `valid` | bool [N] | Valid rows. Invalid rows use their component's base addresses and zero length. |
| `impl` | str, default auto | auto selects triton. torch_native is the eager reference. |

For both implementations, the row width is the final dimension times the element size. The descriptor operator leaves KV payloads untouched.

## Returns

| Output | Type and shape | Meaning |
| --- | --- | --- |
| source, destination addresses | int64 [2*N] | Byte addresses for each descriptor, CKV followed by KPE. |
| lengths | int32 [2*N] | Copy sizes in bytes. |
| count | int32 [1] | Descriptor count, including invalid rows. |

Index and metadata tensors are on the same device. Outputs use that device.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.mem_cache import copy_rows_metadata

sources = tuple(torch.empty((4, width), dtype=torch.bfloat16, device="npu")
                for width in (512, 64))
destinations = tuple(torch.empty_like(tensor) for tensor in sources)
rows = torch.tensor([1, 3], dtype=torch.int32, device="npu")
valid = torch.tensor([True, False], device="npu")
src, dst, lengths, count = copy_rows_metadata(
    sources, destinations, rows, rows, valid, impl="auto",
)
assert lengths.tolist() == [1024, 0, 128, 0]
assert count.item() == 4
```
