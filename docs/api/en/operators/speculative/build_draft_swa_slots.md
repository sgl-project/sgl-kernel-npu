# build_draft_swa_slots

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Unsupported | Supported |
| `torch_native` | Unsupported | Supported |

The default `impl="auto"` selects the same implementation as `"triton"`. All
implementations are registered for arch35 (A5) only; on arch22 they raise
`UnsupportedGenerationError`. Registration does not establish hardware
validation; the table records the currently verified status.

## Signature

```python
from sgl_kernel_npu.operators.speculative import (
    DraftSWAReplay,
    build_draft_swa_slots,
)


def build_draft_swa_slots(
    seq_lens,
    req_pool_indices,
    valid_from,
    page_table,
    slots_out,
    lengths_out,
    *,
    window,
    draft_width,
    page_size,
    ring_size=0,
    replay=None,
    impl="auto",
):
    ...
```

## Description

Builds physical FlashMLA KV-cache slots and valid lengths for a block-noncausal
DSpark draft window. `slots_out` and `lengths_out` are updated in place and the
function returns `None`.

For each query row `q`, let `r = q // draft_width`, and let `prefix_len` be
`seq_lens[r]` when the request is live and `0` otherwise. The window starts at
`start = max(prefix_len - window, 0)`, further floored by
`valid_from[req_pool_indices[r]]` when `valid_from` is provided. Then
`window_len = max(prefix_len - start, 0)` and `length = window_len + draft_width`
when `prefix_len > 0`, otherwise `0`. Valid columns (`c < length`) first cover
the trailing window at positions `start + c` for `c < window_len` and then the
draft block at positions `prefix_len + c - window_len`; invalid columns are
written as `-1`. Padded query rows get length `0` and only `-1` slots.

Two KV addressing modes are supported:

- **Paged mode** (`ring_size == 0`): maps a valid position `p` through
  `page_table[r, p // page_size] * page_size + (p % page_size)`. A negative page
  id or a position outside the page table capacity is written as `-1`.
- **Direct ring mode** (`ring_size > 0`): maps a valid position `p` to
  `req_pool_indices[r] * ring_size + (p % ring_size)` without reading
  `page_table`; a negative request pool slot produces `-1`.

When `replay` is provided, `ring_size` must be positive and the same launch also
refreshes graph-owned replay buffers. `seq_lens` and `req_pool_indices` cover the
full graph bucket, while `replay.live_requests` is the live prefix used by the
physical-slot lookup. Every bucket query writes
`swa_loc[q] = req_pool_indices[r] * ring_size + (positions[q] % ring_size)`. For
the first query of each request, `actual_seq_lengths_kv[r]` is written as
`max(where(seq_lens[r] > 0, final_seq_lens[r], seq_lens[r]), 1)` when
`final_seq_lens` is provided, or derived from the masked raw prefix length plus
`draft_width` when `final_seq_lens is None`. When `cycle_state` is provided, the
first query of each request also writes `cycle_state[r] = int32(req_pool_indices[r])`.

## Parameters and return value

All tensors must be on the same NPU device. Invalid metadata raises `ValueError`.
An empty query bucket (`slots_out.shape[0] == 0`) is a no-op.

| Parameter | Type | Shape / dtype | Default | Description and constraints |
| --- | --- | --- | --- | --- |
| `seq_lens` | `torch.Tensor` | `[>= live requests]`, int32 or int64 | Required | Contiguous per-request prefix lengths; in replay covers the full graph bucket. |
| `req_pool_indices` | `torch.Tensor` | `[>= live requests]`, int32 or int64 | Required | Contiguous per-request state slot indices; in replay covers the full graph bucket. |
| `valid_from` | `torch.Tensor \| None` | `[slots]`, int32 or int64 | Required (may be `None`) | Optional contiguous per-state-slot first valid ring position. |
| `page_table` | `torch.Tensor` | `[rows, max_pages]`, int32 or int64 | Required | Logical-to-physical page table with column stride 1; unused when `ring_size > 0`. |
| `slots_out` | `torch.Tensor` | `[queries, 1, sparse_width]`, int32 or int64 | Required | Contiguous output slots updated in place (`-1` for invalid columns). |
| `lengths_out` | `torch.Tensor` | `[queries, 1]`, int32 or int64 | Required | Contiguous output lengths updated in place. |
| `window` | `int` | - | Required | Nonnegative SWA window length. |
| `draft_width` | `int` | - | Required | Positive number of draft queries per request. |
| `page_size` | `int` | - | Required | Positive page size. |
| `ring_size` | `int` | - | `0` | Nonnegative direct SWA ring size; must be positive when `replay` is provided. |
| `replay` | `DraftSWAReplay \| None` | - | `None` | Optional graph-replay buffers refreshed in the same launch. |
| `impl` | `str` | - | `"auto"` | `"auto"`, `"triton"`, or `"torch_native"`. |

| Return value | Type | Description |
| --- | --- | --- |
| result | `None` | Updates `slots_out`, `lengths_out`, and any provided replay buffers in place. |

## triton backend

Launches one Triton program per query row (`grid = (queries,)`) with
compile-time `WINDOW`, `DRAFT_WIDTH`, `PAGE_SIZE`, `SPARSE_WIDTH`, and
`RING_SIZE` constants. Replay pointers are optional pointer arguments, and the
direct ring path never reads `page_table`. Supports NPU graph capture and replay.
`sparse_width` must be a power of two for the Triton backend; other values raise
`ValueError`.

## torch_native backend

Independent pure-PyTorch reference that mirrors the masked paged/direct-ring
slot computation, padded-row behavior, and replay buffer writes, including
derived final lengths when `replay.final_seq_lens is None`.

## Example

```python
import torch
import torch_npu

from sgl_kernel_npu.operators import list_impls
from sgl_kernel_npu.operators.speculative import build_draft_swa_slots

seq_lens = torch.tensor([130, 0], device="npu", dtype=torch.int32)
req_pool_indices = torch.tensor([2, 0], device="npu", dtype=torch.int64)
valid_from = torch.tensor([255, 0, 127], device="npu", dtype=torch.int64)
page_table = torch.tensor([[8, 3, 5], [0, 7, 12]], device="npu", dtype=torch.int32)
slots = torch.empty((8, 1, 256), device="npu", dtype=torch.int32)
lengths = torch.empty((8, 1), device="npu", dtype=torch.int32)

print(list_impls(build_draft_swa_slots))  # ['auto', 'torch_native', 'triton']
build_draft_swa_slots(
    seq_lens,
    req_pool_indices,
    valid_from,
    page_table,
    slots,
    lengths,
    window=128,
    draft_width=4,
    page_size=128,
)
```
