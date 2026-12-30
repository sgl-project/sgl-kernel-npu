# transpose_groups

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Supported | Supported |
| `torch_native` | Supported | Supported |

## Signature

```python
from sgl_kernel_npu.operators.data_move import transpose_groups

def transpose_groups(x, *, out, impl="auto"):
    ...
```

`auto` selects `triton`.

## Description

Swap the first two axes without reordering channels within a group. Pack rows by destination before an exchange or restore groups to row order afterwards.

## Parameters

Input and output must be contiguous, disjoint and on the same NPU. All dimensions must be positive with fewer than `2**31` elements in total.

| Parameter | Type | Description |
| --- | --- | --- |
| `x` | BF16 Tensor `[A,B,D]` | D is a power of two up to 1024. |
| `out` | BF16 Tensor `[B,A,D]` | Preallocated destination. |
| `impl` | str | Defaults to `auto`. Also accepts `triton` or `torch_native`. |

## Return value

| Value | Type | Description |
| --- | --- | --- |
| `out` | BF16 Tensor `[B,A,D]` | The supplied buffer with `out[b,a,:] = x[a,b,:]`. |

## triton

Tile the longer of the first two axes and write contiguous channel blocks directly to the destination layout.

## torch_native

Use `out.copy_(x.transpose(0, 1))`.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.data_move import transpose_groups

x = torch.randn(388, 4, 256, device="npu", dtype=torch.bfloat16)
out = x.new_empty(4, 388, 256)
transpose_groups(x, out=out)
torch.testing.assert_close(out, x.transpose(0, 1), rtol=0, atol=0)
```
