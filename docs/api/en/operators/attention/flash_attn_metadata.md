# flash_attn_metadata

Scheduling metadata for the bundled dense [flash_attn](flash_attn.md) operator.

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `cann_ops_transformers_cann920` / `auto` | Unsupported | Supported when packaged |

Requires **ARCH35 (3510), CANN 9.2.0 or later**, and a wheel containing both `flash_attn` and `flash_attn_metadata`, their Python bindings and native kernels. ARCH22 (2201) is unsupported: the capability query returns false, and direct calls are rejected by the operator registry.

The current CANN 9.2.0 main build profile selects the pair only for arch35. Build profiles are selected by CANN version separately; accepting a newer runtime does not create a build profile for that version.

## Signature

`auto` and `cann_ops_transformers_cann920` select the same bundled CANN implementation. The backend name is retained for compatibility; this API has no fallback implementation.

```python
from sgl_kernel_npu.operators.attention import flash_attn_metadata

def flash_attn_metadata(
    num_heads_q,
    num_heads_kv,
    head_dim,
    *,
    head_dim_v=None,
    cu_seqlens_q=None,
    cu_seqlens_kv=None,
    seqused_q=None,
    seqused_kv=None,
    batch_size=None,
    max_seqlen_q=None,
    max_seqlen_kv=None,
    mask_mode=None,
    win_left=None,
    win_right=None,
    layout_q=None,
    layout_kv=None,
    layout_out=None,
    is_grad_enabled=False,
    dropout_p=0.0,
    impl="auto",
):
    ...
```

## Description

Builds an opaque NPU scheduling plan; it does not compute attention. Pass the returned tensor unchanged to `flash_attn(..., metadata=metadata)`.

The producer and consumer must use identical sequence lengths, head counts, QK/value dimensions, maximum-length attributes, layouts, mask/window and dropout settings. The two calls do not validate their mutual consistency. With unequal QK/value widths, explicitly pass `head_dim_v`, for example `head_dim=192, head_dim_v=128`.

## Parameters and return value

Length tensors are contiguous INT32 tensors on the current NPU. `B` is the request count, with `0 < B < 65536`; `Tq`/`Tkv` are physical packed token counts. All parameters after `head_dim` are keyword-only.

| Parameter | Type / shape / dtype | Default | Meaning and constraints |
| --- | --- | --- | --- |
| `num_heads_q`, `num_heads_kv` | `int` | Required | Positive local head counts; query heads must be divisible by KV heads. |
| `head_dim` | `int` | Required | Query/key head width, matching Q and K. |
| `head_dim_v` | Optional `int` | `None` | Value width; `None` becomes native `-1`, meaning the same width as `head_dim`. Pass explicitly when widths differ. |
| `cu_seqlens_q`, `cu_seqlens_kv` | Optional Tensor `[B+1]`; int32 | `None` | Physical segment offsets for TND Q/KV, starting at zero and ending at `Tq`/`Tkv`. Paged KV uses no cumulative KV tensor. |
| `seqused_q`, `seqused_kv` | Optional Tensor `[B]`; int32 | `None` | Valid lengths, bounded by the corresponding physical segments/cache capacity. Paged KV requires `seqused_kv`, including cached prefixes. |
| `batch_size` | Optional `int` | `None` | Request count; omission becomes native `-1` and requires a length tensor from which B can be inferred. |
| `max_seqlen_q`, `max_seqlen_kv` | Optional `int` | `None` | Native maximum-length attributes; `None` becomes `-1`. Pass the same normalized values to attention. The wrapper does not read tensor values to infer maxima. |
| `mask_mode` | Optional `int` | `None` | `None` becomes `0`; `0`: unmasked, `3`: right-aligned causal, `4`: right-aligned sliding window. |
| `win_left`, `win_right` | Optional `int` | `None` | `None` becomes `-1` (unbounded). Mode 4 uses window spans; modes 0/3 use `-1`. |
| `layout_q` | Optional `str` | `None` | `BSND`, `BNSD`, or `TND`; `None` becomes `BSND`. |
| `layout_kv` | Optional `str` | `None` | `BSND`, `BNSD`, `TND`, `PA_BBND`, `PA_BNBD`, or `PA_NZ`; `None` becomes `BSND`. |
| `layout_out` | Optional `str` | `None` | Output layout matching attention; `None` becomes `BSND`. |
| `is_grad_enabled` | `bool` | `False` | Request native backward scheduling data. When true, both maximum-length attributes must be nonnegative. Use false for inference. |
| `dropout_p` | `float` | `0.0` | Native dropout probability; must match attention. Use zero for inference. |
| `impl` | `str` | `"auto"` | `auto` or `cann_ops_transformers_cann920`. |

The `(head_dim, head_dim_v)` pairs are `(64,64)`, `(72,72)`, `(128,128)`, `(256,256)` and `(192,128)` for the bundled dense kernel.

For TND, supply the corresponding cumulative lengths. BSND/BNSD do not accept cumulative lengths: Q requires `seqused_q`, or positive `batch_size` and `max_seqlen_q`; KV requires `seqused_kv` or positive `max_seqlen_kv`. The wrapper checks these structural requirements without reading device tensor values.

| Return value | Type / shape / dtype | Meaning |
| --- | --- | --- |
| `metadata` | Tensor `[M]`; int32 on the current NPU | Native scheduling plan. Its capacity is determined by the native implementation; do not hard-code its length or modify its contents. |

## cann_ops_transformers_cann920 backend

Loads the wheel's private ops-transformer implementation; its first call may compile the C++ bridge. Native load, ABI and execution errors propagate.

Metadata can be shared between layers in one forward when all scheduling inputs match; layer ID, physical KV page IDs, sink logits and softmax scale are not metadata inputs. Full attention, SWA windows or different head geometries require different plans.

Regenerate metadata whenever lengths, padding, scheduling attributes or device change. Updating a length tensor in place does not update an already computed plan. During graph capture, record the metadata producer before attention and rebuild it for each capture after warmup. Replay then executes the captured producer against the updated length buffers. Keep separate captured plans for separate graph buckets.

## Example

Run with a compatible installed wheel and CANN runtime; no repository working directory is required. These are the metadata arguments for BF16 paged decoding with a 128-token causal window. The [attention example](flash_attn.md#example) shows the complete producer/consumer pair.

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.attention import flash_attn_metadata

common = dict(
    cu_seqlens_q=torch.tensor([0, 1], device="npu", dtype=torch.int32),
    cu_seqlens_kv=None,
    seqused_q=torch.tensor([1], device="npu", dtype=torch.int32),
    seqused_kv=torch.tensor([128], device="npu", dtype=torch.int32),
    max_seqlen_q=1,
    max_seqlen_kv=-1,
    mask_mode=4,
    win_left=127,
    win_right=0,
    layout_q="TND",
    layout_kv="PA_BBND",
    layout_out="TND",
    dropout_p=0.0,
)
metadata = flash_attn_metadata(
    8, 2, 64, head_dim_v=64, batch_size=1, is_grad_enabled=False,
    impl="cann_ops_transformers_cann920", **common,
)
# Pass metadata and the same common arguments to flash_attn.
print(metadata.shape, metadata.dtype)
```
