# copy_qsa_fia_output

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Supported | Supported |
| `torch_native` | Supported | Supported |

## Signature

```python
from sgl_kernel_npu.operators.attention import copy_qsa_fia_output

copy_qsa_fia_output(result, selected, output, *, impl="auto")
```

The default, `auto`, selects `triton`.

## Description

Write FIA results back to the batch. For query t, output[t] = result[t] if selected[t] is true, otherwise output[t] = 0. This discards the dummy token used for empty mask rows.

## Parameters and return values

All tensors are on the same NPU.

Callers must ensure that `result` and `output` do not partially overlap in memory. For example, with `result=buf[:2]` and `output=buf[1:3]`, writing `output[0]` can overwrite `result[1]` before it is read.

| Parameter | Type and shape | Meaning and constraints |
| --- | --- | --- |
| `result` | BF16/FP16 [T, H, D] | Contiguous attention results indexed by query, head and feature. |
| `selected` | bool [T] | Contiguous row flags returned by build_qsa_fia_mask. |
| `output` | Tensor [T, H, D] | Writable destination matching result's dtype. Strided views must have nonoverlapping elements. |
| `impl` | str | Keyword-only, one of `"auto"`, `"triton"`, `"torch_native"`. |

| Return value | Meaning |
| --- | --- |
| None | Writes to output in place. |

## triton backend

Copies selected rows and zeroes the others in one kernel.

## torch_native backend

Selects rows with torch.where and copies them into output.

## Example

```python
import torch
from sgl_kernel_npu.operators.attention import copy_qsa_fia_output

result = torch.ones(2, 3, 256, dtype=torch.bfloat16, device="npu")
selected = torch.tensor([True, False], device=result.device)
out = torch.empty_like(result)
copy_qsa_fia_output(result, selected, out)
assert out[:, 0, 0].tolist() == [1, 0]
```
