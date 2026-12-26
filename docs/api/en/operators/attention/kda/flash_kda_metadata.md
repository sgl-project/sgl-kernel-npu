# flash_kda_metadata

Build an INT32 schedule for [flash_kda](flash_kda.md) before graph capture. Both `auto` and `cannbot_dsl` require ARCH35 and CANNBot DSL. TND requires contiguous INT32 device offsets [B+1] increasing strictly from 0 to seqlens (total tokens).

## Hardware support

| Implementation | ARCH22 | ARCH35 |
| --- | --- | --- |
| `auto` | Unsupported | Supported |
| `cannbot_dsl` | Unsupported | Supported |

## Signature

```python
from sgl_kernel_npu.operators.attention.kda import flash_kda_metadata

def flash_kda_metadata(
    cu_seqlens=None,
    seqused=None,
    *,
    batch_size,
    nheads_qk,
    nheads_v,
    seqlens,
    headdim_qk=128,
    headdim_v=128,
    layout="TND",
    impl="auto",
):
    ...
```

## Parameters

| Name | Type and shape | Description |
| --- | --- | --- |
| `cu_seqlens` | `INT32 [B+1]` | Packed offsets from 0 to T on the NPU. |
| `seqused` | `INT32 [B]` | Optional used lengths. Leave unset for packed TND. |
| `batch_size` | `int` | Number of sequences B. |
| `nheads_qk` | `int` | Number of query and key heads Hq. |
| `nheads_v` | `int` | Value head count Hv, a multiple of Hq up to 96. |
| `seqlens` | `int` | Total packed token count T. |
| `headdim_qk, headdim_v` | `int` | Both must be 128. |
| `layout` | `str` | Use TND for packed input. |
| `impl` | `str` | auto selects cannbot_dsl. |

## Returns

| Name | Type and shape | Description |
| --- | --- | --- |
| `metadata` | `INT32` | Opaque device schedule. Pass it unchanged to flash_kda. |

## `cannbot_dsl`

Create offsets outside inference mode. Reuse the original tensors across matching layers in a forward. Eager calls fall back to reading and validating the schedule if offsets or metadata are replaced, unversioned or modified. Invalid schedules can raise ValueError.

Target environment is Ascend 950 with CANN 9.2.0 and `cannbot-dsl==0.8.5`. Version 0.8.0 lacks `from_tensor` and `cube_fill_l1_zero`.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.attention.kda import flash_kda_metadata

cu = torch.tensor([0, 64], dtype=torch.int32, device="npu")
metadata = flash_kda_metadata(cu, batch_size=1, nheads_qk=2, nheads_v=2, seqlens=64)
print(metadata.shape, metadata.dtype)
```
