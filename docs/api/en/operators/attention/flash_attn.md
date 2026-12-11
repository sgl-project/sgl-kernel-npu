# flash_attn

Dense, non-quantized attention from the ops-transformer operators bundled in the installed wheel.

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `cann_ops_transformers_cann920` / `auto` | Unsupported | Supported when packaged |

Requires **ARCH35 (3510), CANN 9.2.0 or later**, and a wheel containing both `flash_attn` and `flash_attn_metadata`, their Python bindings and native kernels. ARCH22 (2201) is unsupported: the capability query returns false, and direct calls are rejected by the operator registry.

The current CANN 9.2.0 main build profile selects the pair only for arch35. Build profiles are selected by CANN version separately; accepting a newer runtime does not create a build profile for that version.

## Signature

`auto` selects the same bundled CANN implementation as `cann_ops_transformers_cann920`. The backend name is retained for compatibility; it does not restrict the runtime to exactly CANN 9.2.0. There is no `torch_native` or Triton fallback in this API.

```python
from sgl_kernel_npu.operators.attention import flash_attn

def flash_attn(
    q,
    k,
    v,
    block_table=None,
    cu_seqlens_q=None,
    cu_seqlens_kv=None,
    seqused_q=None,
    seqused_kv=None,
    sinks=None,
    attn_mask=None,
    metadata=None,
    softmax_scale=1.0,
    mask_mode=0,
    win_left=-1,
    win_right=-1,
    max_seqlen_q=-1,
    max_seqlen_kv=-1,
    layout_q="BSND",
    layout_kv="BSND",
    layout_out="BSND",
    return_softmax_lse=False,
    dropout_p=0.0,
    seed=None,
    offset=None,
    *,
    impl="auto",
):
    ...
```

## Description

Computes attention from separate Q, K and V tensors, including grouped-query attention and paged KV caches. With dropout disabled, each query head computes

$$
A_{ij}=\alpha Q_iK_j^\top+M_{ij},\qquad
Z_i=\sum_j e^{A_{ij}}+\delta,\qquad
O_i=\frac{\sum_j e^{A_{ij}}V_j}{Z_i}.
$$

Here $\alpha$ is `softmax_scale`; masked positions have $M_{ij}=-\infty$. Without a sink, $\delta=0$; with per-head sink logit $s_n$:

$$
\delta=e^{s_n}.
$$

A sink contributes to the softmax denominator without adding a value row.

For right-aligned attention, query position $i$ has key-space position $c=L_{kv}-L_q+i$. Full causal attention uses `mask_mode=3`, `win_left=win_right=-1`, and permits $j\le c$.

Sliding-window attention uses `mask_mode=4`. Let $w_L$ and $w_R$ denote the window spans specified by `win_left` and `win_right`, respectively. When both sides are bounded, the intended interval is:

$$
c-w_L\le j\le c+w_R.
$$

Clip this interval to valid keys; `-1` leaves that side unbounded. The expected mapping for a causal window of 128 tokens including the current token is `win_left=127, win_right=0`. This mapping still requires validation with the repository's boundary cases on the target device.

## Parameters and return value

Use contiguous tensors on the same NPU; the wrapper forwards tensor inputs without layout or dtype conversion. `B` is the request count, `Tq`/`Tkv` are physical packed token counts, `Hq`/`Hkv` are local head counts, `D`/`Dv` are QK/value widths, `P` is the physical page count and `C` is the page size. Head counts must be positive and `Hq` must be divisible by `Hkv`.

| Parameter | Type / shape / dtype | Default | Meaning and constraints |
| --- | --- | --- | --- |
| `q` | Tensor; `[Tq,Hq,D]` (TND), `[B,Sq,Hq,D]` (BSND), or `[B,Hq,Sq,D]` (BNSD); BF16/FP16 | Required | Query tensor. |
| `k`, `v` | Tensor; same dtype as `q` | Required | Key and value tensors in `layout_kv`. PA_BBND uses `[P,C,Hkv,D]` and `[P,C,Hkv,Dv]`; dense BSND/BNSD/TND uses the corresponding sequence layout. |
| `block_table` | Optional Tensor `[B,L]`; int32 | `None` | Required for paged KV. Used entries must be valid physical page IDs; each row must cover its valid KV length. |
| `cu_seqlens_q`, `cu_seqlens_kv` | Optional Tensor `[B+1]`; int32 | `None` | Physical segment offsets for TND Q/KV, starting at zero and ending at `Tq`/`Tkv`. Paged KV uses `cu_seqlens_kv=None`. |
| `seqused_q`, `seqused_kv` | Optional Tensor `[B]`; int32 | `None` | Valid lengths within physical segments. Paged KV requires `seqused_kv`, including any cached prefix. |
| `sinks` | Optional Tensor `[Hq]`; float32 | `None` | Per-query-head sink logits; omit to disable sinks. |
| `attn_mask` | Optional Tensor `[2048,2048]`; int8 | `None` | Modes 3/4 require the compressed upper-triangular mask, with ones above the diagonal. Mode 0 uses no mask. |
| `metadata` | Optional Tensor `[M]`; int32 | `None` | Pass the result of [flash_attn_metadata](flash_attn_metadata.md), generated with matching lengths, heads, dimensions, layouts, maxima, mask/window and dropout attributes. |
| `softmax_scale` | `float` | `1.0` | QK score multiplier; set explicitly, for example `D**-0.5`. |
| `mask_mode` | `int` | `0` | `0`: unmasked; `3`: right-aligned causal; `4`: right-aligned sliding window. |
| `win_left`, `win_right` | `int` | `-1` | Mode 4 window spans; `-1` means unbounded. Keep both `-1` for modes 0/3. |
| `max_seqlen_q`, `max_seqlen_kv` | `int` | `-1` | Native maximum-length attributes; pass the same values to metadata generation. They affect native scheduling/template selection. |
| `layout_q` | `str` | `"BSND"` | `BSND`, `BNSD`, or `TND`. |
| `layout_kv` | `str` | `"BSND"` | `BSND`, `BNSD`, `TND`, `PA_BBND`, `PA_BNBD`, or `PA_NZ`; tensors must obey the selected native layout. |
| `layout_out` | `str` | `"BSND"` | `TND`, `BSND`, or `BNSD`, subject to native layout combinations. TND queries require TND output; BSND queries use BSND, and BNSD queries allow BNSD or BSND. |
| `return_softmax_lse` | `bool` | `False` | Whether to return FP32 softmax log-sum-exp. |
| `dropout_p` | `float` | `0.0` | Native dropout probability; keep zero for inference and match metadata generation. |
| `seed`, `offset` | Optional Tensor | `None` | Native dropout RNG inputs, forwarded unchanged; leave `None` when dropout is disabled. |
| `impl` | `str`, keyword-only | `"auto"` | `auto` or `cann_ops_transformers_cann920`. |

The bundled dense kernel accepts `(D,Dv)` pairs `(64,64)`, `(72,72)`, `(128,128)`, `(256,256)` and `(192,128)`. Paged KV uses a page size from 16 to 1024, divisible by 16. Metadata requires `0 < B < 65536`. Native layout-specific restrictions still apply.

The return value is `(out, lse)`.

| Return value | Type / shape / dtype | Meaning |
| --- | --- | --- |
| `out` | Tensor; same dtype/device as `q`; `[Tq,Hq,Dv]` (TND), `[B,Sq,Hq,Dv]` (BSND), or `[B,Hq,Sq,Dv]` (BNSD) | Attention output. |
| `lse` | Tensor; float32 on `q.device`; `[Hq,Tq]` for TND queries or `[B,Hq,Sq]` for other query layouts | Softmax log-sum-exp when enabled; an empty `[0]` tensor when disabled. |

## cann_ops_transformers_cann920 backend

Loads only the wheel's private ops-transformer package. The first call may compile its C++ bridge. Missing optional operators are reported by `supports_dense_flash_attn_sinks()` as unavailable; a declared but broken installation raises its load/ABI error. The query checks binding availability, not kernel execution or numerical accuracy.

Generate metadata before attention. Reuse it across layers only while sequence lengths and all scheduling attributes are identical; Full and SWA layers need separate plans. Regenerate it when lengths change, including decode steps and graph padding. For device graph replay, capture metadata generation before its consumers so each replay recomputes the plan from updated length tensors; do not reuse a warmup-only plan. See [flash_attn_metadata](flash_attn_metadata.md).

## Example

Run in an environment with a compatible installed wheel and CANN runtime; no repository working directory is required. This BF16 paged example decodes one token against 128 KV tokens with eight query heads, two KV heads and per-head sinks.

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.attention import flash_attn, flash_attn_metadata

device = "npu"
q = torch.randn((1, 8, 64), device=device, dtype=torch.bfloat16) * 0.1
k = torch.randn((2, 64, 2, 64), device=device, dtype=torch.bfloat16) * 0.1
v = torch.randn_like(k)
table = torch.tensor([[0, 1]], device=device, dtype=torch.int32)
sinks = torch.zeros(8, device=device, dtype=torch.float32)
mask = torch.ones((2048, 2048), device=device, dtype=torch.int8).triu(1)
common = dict(
    cu_seqlens_q=torch.tensor([0, 1], device=device, dtype=torch.int32),
    cu_seqlens_kv=None,
    seqused_q=torch.tensor([1], device=device, dtype=torch.int32),
    seqused_kv=torch.tensor([128], device=device, dtype=torch.int32),
    max_seqlen_q=1,
    max_seqlen_kv=-1,
    mask_mode=3,
    win_left=-1,
    win_right=-1,
    layout_q="TND",
    layout_kv="PA_BBND",
    layout_out="TND",
    dropout_p=0.0,
)
metadata = flash_attn_metadata(
    8, 2, 64, head_dim_v=64, batch_size=1, is_grad_enabled=False, **common
)
out, lse = flash_attn(
    q, k, v, block_table=table, sinks=sinks, attn_mask=mask,
    metadata=metadata, softmax_scale=64**-0.5,
    return_softmax_lse=True, impl="cann_ops_transformers_cann920", **common,
)
print(out.shape, lse.shape)  # [1, 8, 64], [8, 1]
```

For a 128-token causal sliding window, set `mask_mode=4, win_left=127, win_right=0` in `common` and regenerate metadata before calling attention.
