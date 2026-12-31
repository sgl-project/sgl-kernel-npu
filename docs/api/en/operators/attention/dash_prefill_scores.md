# dash_prefill_scores

## Hardware support

| Implementation | arch22 (2201) | arch35 (3510) |
| --- | --- | --- |
| `torch_native` | Supported | Supported |

`auto` aliases `torch_native`; there is no Triton implementation for this
score-preparation helper. The NPU route computes prefill scores with torch
matmuls.

## Signature

```python
from sgl_kernel_npu.operators.attention import dash_prefill_scores

def dash_prefill_scores(
    *,
    idx_q,
    k_bar,
    block_table,
    req,
    keep,
    out,
    off,
    n,
    W,
    inv_sqrt_d,
    cu_seqlens_q_host,
    context_lens_host=None,
    seq_lens_host=None,
    block_size,
    local_blocks,
    impl="auto",
):
    ...
```

`impl` is keyword-only. `auto` selects `torch_native`.

## Description

Compute DASH prefill block scores for query rows `[off, off + n)` into a
caller-owned chunk buffer. For each request, the operator computes one query
matrix times page-summary matrix and clamps the scaled score:

```text
score[q, b] = clamp(idx_q[q] @ k_bar[page(b)].T * inv_sqrt_d, -1e4, 1e4)
```

Columns not allowed by `keep` (causal-remote and live-length mask) are written
as the `-1e9` sentinel.

## Parameters and return values

| Parameter | Type / shape | Description |
| --- | --- | --- |
| `idx_q` | Tensor `[total_q, D]`; FP16/BF16 | Query index vectors. |
| `k_bar` | Tensor `[num_pages, D]`; FP32 | Page-summary keys. |
| `block_table` | Tensor `[num_requests, max_blocks]`; INT32/INT64 | Logical-to-physical page table. |
| `req` | Tensor `[total_q]`; INT32/INT64 | Request index per query row. Accepted for SGLang interface parity; the current `torch_native` implementation segments rows from `cu_seqlens_q_host` and does not use this tensor. |
| `keep` | Tensor `[total_q, W]`; bool | Causal-remote and live-length block mask. |
| `out` | Tensor `[n, W]`; FP32 | Score destination written in place. |
| `off` | int | First query row of this chunk. |
| `n` | int | Number of query rows in this chunk. |
| `W` | int | Logical block width. |
| `inv_sqrt_d` | float | Score scale. |
| `cu_seqlens_q_host` | list[int] | Cumulative query lengths on the host. |
| `context_lens_host` | list[int] or None | Optional prefix lengths on the host; enables per-request score-width cropping. |
| `seq_lens_host` | list[int] or None | Optional live KV lengths on the host; enables per-request score-width cropping. |
| `block_size` | int | Tokens per sparse block. |
| `local_blocks` | int | Number of local window blocks. |
| `impl` | str, keyword-only, default `"auto"` | `auto` or `torch_native`. |

The operator returns `None` and writes `out`.

## torch_native backend

An independent torch implementation computes one matmul per request, crops the
score width when host lengths are available, clamps the scores and applies the
`keep` mask. It is the only implementation for this score-preparation helper.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.attention import dash_prefill_scores

rows, dim, W, block_size = 2, 8, 2, 2
idx_q = torch.randn(rows, dim, device="npu", dtype=torch.bfloat16)
k_bar = torch.randn(2, dim, device="npu", dtype=torch.float32)
table = torch.tensor([[0, 1]], dtype=torch.int32, device="npu")
req = torch.zeros(rows, dtype=torch.int64, device="npu")
keep = torch.ones(rows, W, dtype=torch.bool, device="npu")
out = torch.empty(rows, W, device="npu", dtype=torch.float32)
dash_prefill_scores(
    idx_q=idx_q,
    k_bar=k_bar,
    block_table=table,
    req=req,
    keep=keep,
    out=out,
    off=0,
    n=rows,
    W=W,
    inv_sqrt_d=dim**-0.5,
    cu_seqlens_q_host=[0, rows],
    context_lens_host=[0],
    seq_lens_host=[rows],
    block_size=block_size,
    local_blocks=0,
)
```
