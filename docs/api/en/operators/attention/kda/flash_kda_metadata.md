# flash_kda_metadata

Build an INT32 schedule for [flash_kda](flash_kda.md) before graph capture. Both `auto` and `cannbot_dsl` require ARCH35 and CANNBot DSL. TND requires contiguous INT32 device offsets [B+1] increasing strictly from 0 to seqlens (total tokens).

Create offsets outside inference mode. Reuse the original tensors across matching layers in a forward. Eager calls fall back to reading and validating the schedule if offsets or metadata are replaced, unversioned or modified. Invalid schedules can raise ValueError.

Target environment is Ascend 950 with CANN 9.2.0 and `cannbot-dsl==0.8.5`. Version 0.8.0 lacks `from_tensor` and `cube_fill_l1_zero`.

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
