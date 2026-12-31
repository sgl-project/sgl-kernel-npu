# dash_sparse_attn_decode

## Hardware support

| Implementation | arch22 (2201) | arch35 (3510) |
| --- | --- | --- |
| `triton` | Supported | Supported |
| `torch_native` | Supported | Supported |

`auto` prefers `triton` when the tensor shape satisfies its constraints and
otherwise falls back to `torch_native`. Requesting `impl="triton"` raises for an
unsupported shape rather than switching backends.

## Signature

```python
from sgl_kernel_npu.operators.attention import dash_sparse_attn_decode

def dash_sparse_attn_decode(
    q,
    k_cache,
    v_cache,
    topk_idx,
    blk_bias,
    block_table,
    seq_lens,
    num_kv_heads,
    sm_scale,
    output,
    decode_query_len,
    local_blocks=0,
    sparse_block_size=32,
    real_topk=None,
    *,
    impl="auto",
):
    ...
```

`impl` is keyword-only. `auto` prefers `triton`, with `torch_native` as the
fallback for unsupported shapes.

## Description

DASH block-sparse decode attention over paged KV with one query token per
request (`decode_query_len == 1`). For each request and KV head, selected remote
logical blocks contribute keys and values with optional `blk_bias`; the local
window blocks contribute without bias. The union is normalized with online
softmax across the selected remote and local keys and written in place into
`output`. Padded `topk_idx` entries are `-1`.

The Triton path requires one query head per KV head (MHA), a power-of-two
`head_dim` in `[32, 256]`, `sparse_block_size == 32`, `decode_query_len == 1`
and router rows shared across heads (`topk_idx.stride(0) == 0`). It also
requires an active router slot count in `[1, 64]` after the optional
`real_topk` clamp. When given, `real_topk` limits all implementations,
including `torch_native`, to the first `real_topk` router slots. Wider router
widths fall back to `torch_native` or raise for explicit `impl="triton"`. The
`torch_native` path supports GQA and is the fallback for shapes outside those
limits.

## Parameters and return values

| Parameter | Type / shape | Description |
| --- | --- | --- |
| `q` | Tensor `[total_q, num_heads, head_dim]`; FP16/BF16 | Decode query states. |
| `k_cache` | Tensor `[num_pages, sparse_block_size, num_kv_heads, head_dim]`; `q.dtype` | Paged keys. |
| `v_cache` | Same shape/dtype as `k_cache` | Paged values. |
| `topk_idx` | Tensor `[num_kv_heads, total_q, topk]`; INT32 | Selected logical blocks with `-1` padding; Triton requires stride 0 across heads. |
| `blk_bias` | Tensor `[num_kv_heads, total_q, topk]`; FP32 or None | Optional additive log-prior bias for remote slots. |
| `block_table` | Tensor `[num_requests, max_blocks]`; INT32/INT64 | Logical-to-physical page mapping. |
| `seq_lens` | Tensor `[num_requests]`; INT32/INT64 | Live KV lengths. |
| `num_kv_heads` | int | KV head count. |
| `sm_scale` | float | Softmax scale. |
| `output` | Tensor `[total_q, num_heads, head_dim]`; `q.dtype` | Output written in place. |
| `decode_query_len` | int | Query tokens per request; must be `1`. |
| `local_blocks` | int, default `0` | Number of local window blocks. |
| `sparse_block_size` | int, default `32` | Tokens per KV page / sparse block. |
| `real_topk` | int or None, default None | Optional number of active router slots read by all implementations (slots `>= real_topk` are ignored); Triton requires the active count in `[1, 64]`. |
| `impl` | str, keyword-only, default `"auto"` | `auto`, `triton` or `torch_native`. |

The operator returns `None` and writes `output`.

## triton backend

One program per `(request, KV head)` streams the selected pages with Ascend
vector cores and folds the local window into the online-softmax accumulator.
The Triton launch passes tensor strides directly (including `v_cache` and
`seq_lens` strides) and checks router row strides, MHA layout, `v_cache` shape
match with `k_cache`, head dimension, block size, router sharing and the active
slot limit before starting the kernel; the kernel statically unrolls one
iteration per active router slot.

## torch_native backend

An independent torch implementation gathers the selected pages, applies the
remote/local masks and optional biases, normalizes all-inf or padded rows to
zero, and writes the output. It supports GQA and serves as the accuracy
reference.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.attention import dash_sparse_attn_decode

heads, dim, block_size, pages = 2, 32, 32, 2
q = torch.randn(1, heads, dim, device="npu", dtype=torch.bfloat16)
k = torch.randn(pages, block_size, heads, dim, device="npu", dtype=torch.bfloat16)
v = torch.randn_like(k)
topk = torch.tensor([[[0, 1]]], dtype=torch.int32, device="npu").expand(heads, 1, 2)
table = torch.tensor([[0, 1]], dtype=torch.int32, device="npu")
seq = torch.tensor([40], dtype=torch.int32, device="npu")
out = torch.empty_like(q)
dash_sparse_attn_decode(
    q, k, v, topk, None, table, seq, heads, 0.5, out, 1,
    local_blocks=1, sparse_block_size=block_size,
)
```
