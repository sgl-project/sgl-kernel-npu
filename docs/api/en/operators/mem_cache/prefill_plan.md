# prefill_plan

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Supported | Supported |
| `torch_native` | Supported | Supported |

Five operator tests passed on Ascend A3 (`Ascend910_9362`) and Ascend 950DT (`Ascend950DT_9572`) with CANN 9.2.0 B050. They compare Triton with `torch_native` for `int32` and `int64` request tables and compact and padded current KV, and check Triton graph replay after input changes. A separate `torch_native` eager check passed for zero tokens. A2 remains unverified.

## Signature

```python
from sgl_kernel_npu.operators.mem_cache import prefill_plan

prefill_plan(
    requests, lengths, table, total, max_length, request_rows, context_len, *,
    current_metadata=None, current_valid=None, max_current_width=0, impl="auto",
)
```

## Description

Build packed host gathers and optionally map rows that can be gathered from the current device KV. Negative requests and nonpositive lengths contribute no packed rows.

## Parameters

| Parameter | Type and shape | Meaning |
| --- | --- | --- |
| `requests`, `lengths` | int32/int64 [B] | Request slots and visible lengths. |
| `table` | int32/int64 [request rows, context] | Physical host row indices. Request and position indices are clamped to the declared table bounds. |
| `total`, `max_length` | int | Sum of contributing lengths and an upper bound on each contributing length. |
| `request_rows`, `context_len` | int | Positive bounds within the input request table. |
| `current_metadata` | contiguous int64 [4*B], default None | Four consecutive [B] vectors of packed starts, prefixes, extend lengths and allocated widths. |
| `current_valid` | bool [N], default None | Validity of each current row, including padding. Supply together with current_metadata. |
| `max_current_width` | int, default 0 | Upper bound on each allocated current width. |
| `impl` | str, default auto | auto selects triton. torch_native is the eager reference. |

Pack current spans consecutively. For a live request with a positive slot, prefix + extend must fit its visible length. Total and maximum widths are provided by the caller so Triton can launch without synchronizing to read device values.

## Returns

| Output | Type and shape | Meaning |
| --- | --- | --- |
| source, destination | int64 [total] | Physical host row and packed destination index. |
| valid | bool [total] | Valid packed host rows. |
| mapping | tuple or None | When supplied, current source and destination (int64 [N]), current validity (bool [N]), and host gather mask (bool [total]). |

Index and metadata tensors are on the same device. Outputs use that device.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.mem_cache import prefill_plan

request = torch.tensor([1], dtype=torch.int32, device="npu")
length = torch.tensor([2], dtype=torch.int32, device="npu")
table = torch.tensor([[0, 0], [9, 12]], dtype=torch.int32, device="npu")
source, destination, valid, mapping = prefill_plan(
    request, length, table, 2, 2, 2, 2, impl="auto",
)
assert source.tolist() == [9, 12]
```
