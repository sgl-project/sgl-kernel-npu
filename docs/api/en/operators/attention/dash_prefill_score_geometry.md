# dash_prefill_score_geometry

## Hardware support

| Implementation | arch22 (2201) | arch35 (3510) |
| --- | --- | --- |
| `torch_native` | Supported | Supported |

`auto` aliases `torch_native`; there is no Triton implementation for this
geometry helper.

## Signature

```python
from sgl_kernel_npu.operators.attention import dash_prefill_score_geometry

def dash_prefill_score_geometry(
    *,
    row2req,
    cu_seqlens_q,
    context_lens,
    seq_lens,
    W,
    block_size,
    local_blocks,
    impl="auto",
):
    ...
```

`impl` is keyword-only. `auto` selects `torch_native`.

## Description

Compute the per-query-row geometry used by the NPU torch prefill score path.
The operator returns:

- `req`: the request index for each query row;
- `keep`: a `[total_q, W]` bool mask of causal-remote block columns that are
  still inside the request's live KV length.

For query row `q` of request `r`, with
`q_pos = context_lens[r] + (q - cu_seqlens_q[r])`, the block index is
`q_blk = q_pos // block_size`. Column `b` is enabled when:

```text
b <= q_blk - local_blocks
and
b * block_size < seq_lens[r]
```

The geometry depends only on batch metadata, not on a DASH layer's query or
page-summary tensors. SGLang computes it once per prefill step and passes the
resulting `(req, keep)` tuple to every `dash_prefill_scores` call.

## Parameters and return values

| Parameter | Type / shape | Description |
| --- | --- | --- |
| `row2req` | Tensor `[total_q]`; INT32/INT64 | Request index per query row. |
| `cu_seqlens_q` | Tensor `[num_requests + 1]`; INT32/INT64 | Cumulative query lengths. |
| `context_lens` | Tensor `[num_requests]`; INT32/INT64 | Prefix lengths before the query. |
| `seq_lens` | Tensor `[num_requests]`; INT32/INT64 | Live KV lengths. |
| `W` | int | Logical block width. |
| `block_size` | int | Tokens per sparse block. |
| `local_blocks` | int | Number of local window blocks. |
| `impl` | str, keyword-only, default `"auto"` | `auto` or `torch_native`. |

Returns a tuple `(req, keep)`:

| Return value | Type / shape | Description |
| --- | --- | --- |
| `req` | Tensor `[total_q]`; INT64 | Request index per query row. |
| `keep` | Tensor `[total_q, W]`; bool | Causal-remote and live-length block mask. |

## torch_native backend

A pure torch implementation builds `q_blk` from `context_lens` and
`cu_seqlens_q`, broadcasts the block-column comparison over `W`, and returns the
resulting request and mask tensors. It is the only implementation for this
geometry helper.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.attention import dash_prefill_score_geometry

row2req = torch.tensor([0, 0, 1, 1, 1], dtype=torch.int64, device="npu")
cu = torch.tensor([0, 2, 5], dtype=torch.int64, device="npu")
context = torch.tensor([32, 64], dtype=torch.int64, device="npu")
seq = torch.tensor([34, 67], dtype=torch.int64, device="npu")
req, keep = dash_prefill_score_geometry(
    row2req=row2req,
    cu_seqlens_q=cu,
    context_lens=context,
    seq_lens=seq,
    W=8,
    block_size=32,
    local_blocks=1,
)
assert req.shape == (5,)
assert keep.shape == (5, 8)
```
