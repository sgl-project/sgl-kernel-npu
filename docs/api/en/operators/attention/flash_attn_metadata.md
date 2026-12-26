# flash_attn_metadata

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `cann_ops_transformer` | Unsupported | Supported |

## Signature

```python
from typing import Optional
import torch
from sgl_kernel_npu.operators.attention import flash_attn_metadata

def flash_attn_metadata(
    num_heads_q: int,
    num_heads_kv: int,
    head_dim: int,
    *,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_kv: Optional[torch.Tensor] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_kv: Optional[torch.Tensor] = None,
    batch_size: Optional[int] = -1,
    max_seqlen_q: int = -1,
    max_seqlen_kv: int = -1,
    mask_mode: int = 0,
    win_left: int = -1,
    win_right: int = -1,
    layout_q: str = "BSND",
    layout_kv: str = "BSND",
    layout_out: str = "BSND",
    impl: str = "auto",
) -> torch.Tensor: ...
```

`auto` selects `cann_ops_transformer` on Ascend 950 (arch35).

## Description

Build a device schedule for [flash_attn](flash_attn.md) using local head counts, lengths, layouts and mask settings. Use the same settings in the consuming call. The schedule does not contain KV page addresses.

B counts requests, S tokens per sequence, T packed tokens, N heads and D channels per head. Paged KV uses P physical pages of L tokens. All tensor arguments reside on the NPU.

| Layout | Shape |
| --- | --- |
| BSND / BNSD / TND | [B, S, N, D] / [B, N, S, D] / [T, N, D] |
| PA_BBND / PA_BNBD | [P, L, Hkv, D] / [P, Hkv, L, D] |
| PA_NZ | [P, Hkv, D/16, L, 16] |

## Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `num_heads_q` | `int` | Required | Local query head count Hq, a multiple of Hkv. |
| `num_heads_kv` | `int` | Required | Local KV head count Hkv shared by K and V. |
| `head_dim` | `int` | Required | Channels D per head. |
| `cu_seqlens_q` | `Optional[torch.Tensor]` | `None` | Int32 [B+1] packed Q offsets starting at zero. Required for TND Q only. |
| `cu_seqlens_kv` | `Optional[torch.Tensor]` | `None` | Int32 [B+1] packed KV offsets starting at zero. Use only for TND KV on CANN. |
| `seqused_q` | `Optional[torch.Tensor]` | `None` | Int32 [B] valid query lengths within the allocated sequences. |
| `seqused_kv` | `Optional[torch.Tensor]` | `None` | Int32 [B] valid KV lengths. For paged KV exclude unused page slots. |
| `batch_size` | `Optional[int]` | `-1` | Number of requests B. With -1 CANN can infer B from cu_seqlens_q or seqused_q. Supply B if neither is available. |
| `max_seqlen_q` | `int` | `-1` | Upper bound for a single query sequence. -1 leaves it unspecified. |
| `max_seqlen_kv` | `int` | `-1` | Upper bound for a single KV sequence. -1 leaves it unspecified. |
| `mask_mode` | `int` | `0` | 0 attends to all valid keys, 3 is right-aligned causal, 4 is windowed attention. |
| `win_left` | `int` | `-1` | Left window extent in tokens. -1 is unlimited and required for modes 0 and 3. |
| `win_right` | `int` | `-1` | Right window extent in tokens. -1 is unlimited and required for modes 0 and 3. |
| `layout_q` | `str` | `'BSND'` | Query layout: BSND, BNSD or TND. |
| `layout_kv` | `str` | `'BSND'` | Match layout_q for dense KV or use PA_BBND, PA_BNBD or PA_NZ for paged KV. |
| `layout_out` | `str` | `'BSND'` | Match layout_q. BNSD queries also allow BSND output. |
| `impl` | `str` | `'auto'` | `auto`, `cann_ops_transformer` |

## Return value

| Name | Type | Description |
| --- | --- | --- |
| schedule | Tensor | Opaque int32 NPU vector of dynamic length. Pass it as `metadata` to `flash_attn`. |

## cann_ops_transformer backend

Both `auto` and explicit CANN dispatch require CANN 9.2.x and a matching extension. Other SDK versions raise `RuntimeError`. The public signature follows the [CANN 9.2 API](https://www.hiascend.com/en-sg/document/detail/en/CANNCommunityEdition/920/API/aolapi/context/ops-transformer/torchapi_flash_attn.md) and omits the 9.3 additions.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.attention import flash_attn_metadata

device = "npu:0"
num_heads_q, num_heads_kv, head_dim = 8, 2, 128
attrs = dict(
    cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int32, device=device),
    seqused_kv=torch.tensor([65], dtype=torch.int32, device=device),
    max_seqlen_q=1,
    mask_mode=0,
    layout_q="TND",
    layout_kv="PA_BBND",
    layout_out="TND",
)
schedule = flash_attn_metadata(
    num_heads_q, num_heads_kv, head_dim, impl="auto", **attrs
)
```
