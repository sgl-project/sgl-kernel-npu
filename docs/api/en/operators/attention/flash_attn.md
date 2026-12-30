# flash_attn

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `cann_ops_transformer` | Unsupported | Supported |
| `torch_native` | Unsupported | Supported |

## Signature

```python
from typing import Optional, Tuple
import torch
from sgl_kernel_npu.operators.attention import flash_attn

def flash_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    block_table: Optional[torch.Tensor] = None,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_kv: Optional[torch.Tensor] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_kv: Optional[torch.Tensor] = None,
    sinks: Optional[torch.Tensor] = None,
    attn_mask: Optional[torch.Tensor] = None,
    metadata: Optional[torch.Tensor] = None,
    softmax_scale: float = 1.0,
    mask_mode: int = 0,
    win_left: int = -1,
    win_right: int = -1,
    max_seqlen_q: int = -1,
    max_seqlen_kv: int = -1,
    layout_q: str = "BSND",
    layout_kv: str = "BSND",
    layout_out: str = "BSND",
    return_softmax_lse: bool = False,
    impl: str = "auto",
) -> Tuple[torch.Tensor, torch.Tensor]: ...
```

`auto` selects `cann_ops_transformer` on Ascend 950 (arch35).

## Description

Compute non-quantized grouped-query attention. Each KV head serves Hq/Hkv consecutive query heads. With scale s and additive mask M (zero for visible positions and −∞ otherwise), the computation without sinks is

$$S = s Q K^\top + M, \qquad O = \operatorname{softmax}(S)V, \qquad \mathrm{LSE}_i = \log\sum_j e^{S_{ij}}.$$

In mode 3, query i can attend to keys j ≤ i + KV length − Q length within each request.

B counts requests, S tokens per sequence, T packed tokens, N heads and D channels per head. Paged KV uses P physical pages of L tokens. All tensor arguments reside on the NPU.

| Layout | Shape |
| --- | --- |
| BSND / BNSD / TND | [B, S, N, D] / [B, N, S, D] / [T, N, D] |
| PA_BBND / PA_BNBD | [P, L, Hkv, D] / [P, Hkv, L, D] |
| PA_NZ | [P, Hkv, D/16, L, 16] |

## Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `q` | `torch.Tensor` | Required | FP16 or BF16 query, Hq heads in layout_q. |
| `k` | `torch.Tensor` | Required | Key in layout_kv with Hkv heads, same dtype as q. |
| `v` | `torch.Tensor` | Required | Value with the same layout, shape and dtype as k. |
| `block_table` | `Optional[torch.Tensor]` | `None` | Paged KV requires int32 [B, max_pages]. Each row maps logical pages to physical page IDs. |
| `cu_seqlens_q` | `Optional[torch.Tensor]` | `None` | Int32 [B+1] packed Q offsets starting at zero. Required for TND Q only. |
| `cu_seqlens_kv` | `Optional[torch.Tensor]` | `None` | Int32 [B+1] packed KV offsets starting at zero. Use only for TND KV on CANN. |
| `seqused_q` | `Optional[torch.Tensor]` | `None` | Int32 [B] valid query lengths within the allocated sequences. |
| `seqused_kv` | `Optional[torch.Tensor]` | `None` | Int32 [B] valid KV lengths. For paged KV exclude unused page slots. |
| `sinks` | `Optional[torch.Tensor]` | `None` | FP32 [Hq] sink logits, one per query head, included in softmax normalization. |
| `attn_mask` | `Optional[torch.Tensor]` | `None` | CANN requires an int8 [2048, 2048] compressed mask for modes 3 and 4. Omit for mode 0. |
| `metadata` | `Optional[torch.Tensor]` | `None` | CANN requires the int32 schedule from [flash_attn_metadata](flash_attn_metadata.md). Its size is backend-defined. |
| `softmax_scale` | `float` | `1.0` | Multiplier for QKᵀ before softmax. Pass `head_dim**-0.5` for inverse square root scaling. |
| `mask_mode` | `int` | `0` | 0 attends to all valid keys, 3 is right-aligned causal, 4 is windowed attention. |
| `win_left` | `int` | `-1` | Left window extent in tokens. -1 is unlimited and required for modes 0 and 3. |
| `win_right` | `int` | `-1` | Right window extent in tokens. -1 is unlimited and required for modes 0 and 3. |
| `max_seqlen_q` | `int` | `-1` | Upper bound for a single query sequence. -1 leaves it unspecified. |
| `max_seqlen_kv` | `int` | `-1` | Upper bound for a single KV sequence. -1 leaves it unspecified. |
| `layout_q` | `str` | `'BSND'` | Query layout: BSND, BNSD or TND. |
| `layout_kv` | `str` | `'BSND'` | Match layout_q for dense KV or use PA_BBND, PA_BNBD or PA_NZ for paged KV. |
| `layout_out` | `str` | `'BSND'` | Match layout_q. BNSD queries also allow BSND output. |
| `return_softmax_lse` | `bool` | `False` | Request per-row FP32 log-sum-exp values. |
| `impl` | `str` | `'auto'` | `auto`, `cann_ops_transformer`, `torch_native` |

## Return value

| Name | Type | Description |
| --- | --- | --- |
| output | Tensor | Same dtype and device as q, with Hq heads in layout_out. |
| lse | Tensor | FP32 on q.device. Enabled shape [Hq, T] for TND or [B, Hq, S] otherwise. With LSE disabled, CANN 9.2 B069 and torch_native return an empty tensor of shape [0]. |

## cann_ops_transformer backend

Both `auto` and explicit CANN dispatch require CANN 9.2.x and a matching extension. Other SDK versions raise `RuntimeError`. The public signature follows the [CANN 9.2 API](https://www.hiascend.com/en-sg/document/detail/en/CANNCommunityEdition/920/API/aolapi/context/ops-transformer/torchapi_flash_attn.md) and omits the 9.3 additions.

## torch_native backend

Use `impl="torch_native"` for an independent CPU FP32 reference. It ignores scheduling metadata and maximum-length hints. It supports TND Q/output, PA_BBND or PA_BNBD KV, modes 0/3, default windows and no sinks. Supply the page table, Q offsets and valid KV lengths. The reference reconstructs the causal mask from lengths and returns tensors on the query device.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.attention import flash_attn, flash_attn_metadata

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
q = torch.randn(1, num_heads_q, head_dim, dtype=torch.float16, device=device)
k = torch.randn(1, 128, num_heads_kv, head_dim, dtype=q.dtype, device=device)
v = torch.randn_like(k)
block_table = torch.tensor([[0]], dtype=torch.int32, device=device)
output, lse = flash_attn(
    q, k, v, block_table=block_table, metadata=schedule,
    softmax_scale=head_dim**-0.5, return_softmax_lse=True, impl="auto", **attrs,
)
```
