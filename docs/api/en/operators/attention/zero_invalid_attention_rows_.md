# zero_invalid_attention_rows_

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Supported | Not verified |
| `torch_native` | Supported | Not verified |

## Signature

```python
from sgl_kernel_npu.operators.attention import zero_invalid_attention_rows_

zero_invalid_attention_rows_(output, row_status, *, min_valid_slot=None, impl="auto")
```

## Description

Clear invalid query rows in place after attention. The caller supplies either an authoritative live mask or cache locations and an explicit lower bound. No page size is inferred. For a reserved first page, use `min_valid_slot=page_size` only if the cache layout guarantees this rule.

## Parameters and return values

| Parameter | Type and shape | Meaning |
| --- | --- | --- |
| `output` | BF16 or FP16 `[tokens, heads, dim]` | Contiguous writable result. |
| `row_status` | bool, int32 or int64 `[tokens]` | Contiguous vector on the same device, not overlapping `output`. True means live. Integer locations are live when greater than or equal to the threshold. |
| `min_valid_slot` | int or None | Nonnegative int32, required for integer locations and forbidden for masks. |
| `impl` | str | `auto` selects `triton`. Use `torch_native` for the reference. |

Returns `None`. Live rows are unchanged. Empty inputs do not launch a kernel.

## triton backend

Reads only the row status and writes zeros for inactive rows. Does not allocate a replacement result or a temporary mask.

## torch_native backend

Uses in-place `masked_fill_` with a broadcast row mask.

## Example

```python
import torch
from sgl_kernel_npu.operators.attention import zero_invalid_attention_rows_

output = torch.ones((2, 64, 512), dtype=torch.bfloat16, device="npu")
slots = torch.tensor([63, 64], device=output.device)
zero_invalid_attention_rows_(output, slots, min_valid_slot=64)
assert output[0, 0, 0].item() == 0 and output[1, 0, 0].item() == 1
```
