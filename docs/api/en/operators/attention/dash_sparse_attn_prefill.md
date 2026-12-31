# dash_sparse_attn_prefill

## Hardware support

| Implementation | arch22 (2201) | arch35 (3510) |
| --- | --- | --- |
| `torch_native` | Supported | Supported |

`auto` aliases `torch_native`; there is no Triton prefill implementation in this
operator. The `torch_native` implementation is the reference (ground truth) for
prefill attention, so the NPU prefill path uses torch operations rather than a
fused router/attention kernel.

## Signature

```python
from sgl_kernel_npu.operators.attention import dash_sparse_attn_prefill

def dash_sparse_attn_prefill(
    q,
    k_cache,
    v_cache,
    topk_idx,
    blk_bias,
    block_table,
    cu_seqlens_q,
    seq_lens,
    prefix_lens,
    max_query_len,
    num_kv_heads,
    sm_scale,
    output,
    local_blocks=0,
    sparse_block_size=32,
    cu_seqlens_q_host=None,
    prefix_lens_host=None,
    *,
    impl="auto",
):
    ...
```

`impl` is keyword-only. `auto` selects `torch_native`.

## Description

DASH block-sparse prefill attention over paged KV. For every query token in a
request, the operator attends to

- the remote logical blocks selected by `topk_idx`, with an optional additive
  `blk_bias` slot bias, and
- the local window blocks covering
  `[q_pos - local_blocks * sparse_block_size + 1, q_pos]`, without bias.

The union of the selected keys is normalized with softmax and multiplied by the
paged values; the result is written in place into `output`. The current NPU
implementation is MHA-only (`num_heads == num_kv_heads`) and reads the shared
router row.
If a query row has no visible key (for example, all remote slots are `-1`
padding and `local_blocks == 0`), its output row is written as zeros.

## Parameters and return values

| Parameter | Type / shape | Description |
| --- | --- | --- |
| `q` | Tensor `[total_q, num_heads, head_dim]`; FP16/BF16 | Query states. |
| `k_cache` | Tensor `[num_pages, sparse_block_size, num_kv_heads, head_dim]`; `q.dtype` | Paged keys. |
| `v_cache` | Same shape/dtype as `k_cache` | Paged values. |
| `topk_idx` | Tensor `[num_kv_heads, total_q, topk]`; INT32 | Selected remote logical blocks; `-1` is padding. Router rows are shared across heads. |
| `blk_bias` | Tensor `[num_kv_heads, total_q, topk]`; FP32 or None | Optional additive log-prior bias for remote slots. |
| `block_table` | Tensor `[num_requests, max_blocks]`; INT32/INT64 | Logical-to-physical page mapping. |
| `cu_seqlens_q` | Tensor `[num_requests + 1]`; INT32/INT64 | Cumulative query lengths. |
| `seq_lens` | Tensor `[num_requests]`; INT32/INT64 | Live KV lengths. |
| `prefix_lens` | Tensor `[num_requests]`; INT32/INT64 | Prefix lengths before the query. |
| `max_query_len` | int | Upper bound of query length per request. Accepted for SGLang interface parity; the current `torch_native` implementation derives query ranges from `cu_seqlens_q` and `prefix_lens` and does not use this argument. |
| `num_kv_heads` | int | KV head count; must equal `num_heads`. |
| `sm_scale` | float | Softmax scale. |
| `output` | Tensor `[total_q, num_heads, head_dim]`; `q.dtype` | Output written in place. |
| `local_blocks` | int, default `0` | Number of local window blocks. |
| `sparse_block_size` | int, default `32` | Tokens per KV page / sparse block. |
| `cu_seqlens_q_host` | list[int] or None | Optional cumulative query lengths on the host. |
| `prefix_lens_host` | list[int] or None | Optional prefix lengths on the host. |
| `impl` | str, keyword-only, default `"auto"` | `auto` or `torch_native`. |

The operator returns `None` and writes `output`.

## torch_native backend

An independent torch implementation tiles requests and queries, gathers the
dense logical block prefix through the last causal block, applies the remote and
local visibility masks, and writes the result in place. Host lists can be
supplied to avoid per-layer device-to-host synchronization. This backend is the
only implementation for prefill.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.attention import dash_sparse_attn_prefill

total_q, heads, dim = 2, 1, 8
block_size, pages = 2, 2
q = torch.randn(total_q, heads, dim, device="npu", dtype=torch.bfloat16)
k = torch.randn(pages, block_size, heads, dim, device="npu", dtype=torch.bfloat16)
v = torch.randn_like(k)
topk = torch.zeros(1, total_q, 1, dtype=torch.int32, device="npu")
table = torch.tensor([[0, 1]], dtype=torch.int32, device="npu")
cu = torch.tensor([0, total_q], dtype=torch.int32, device="npu")
seq = torch.tensor([3], dtype=torch.int32, device="npu")
prefix = torch.tensor([1], dtype=torch.int32, device="npu")
out = torch.empty_like(q)
dash_sparse_attn_prefill(
    q, k, v, topk, None, table, cu, seq, prefix, total_q, heads, 0.5, out,
    local_blocks=1, sparse_block_size=block_size,
)
```
