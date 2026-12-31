# build_dspark_draft_metadata

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Supported | Supported |
| `torch_native` | Supported | Supported |

The default `impl="auto"` selects the same implementation as `"triton"`.
Registration does not establish hardware validation; the table records the
currently verified status.

## Signature

```python
from sgl_kernel_npu.operators.speculative import build_dspark_draft_metadata

def build_dspark_draft_metadata(
    *,
    positions,
    seq_lens,
    final_lens,
    req_pool,
    start_pos,
    seqused,
    actual_kv,
    sparse_indices,
    sparse_lengths,
    swa_loc,
    page_table,
    num_reqs,
    window,
    draft_width,
    ring,
    page_size,
    valid_from=None,
    impl="auto",
):
    ...
```

## Description

Builds all sliding-window attention (SWA) ring replay metadata for a DSpark
draft verification bucket in place in a single graph-capturable launch. Updating
persistent caller-owned buffers in place allows NPUGraph capture and replay to
bind fixed device addresses without host synchronization.

For a batch of `B` requests (`T = B * draft_width` flattened token rows, where
`request = row // draft_width` and `j = row % draft_width`):

- **Per-token SWA sparse indices and lengths** (`sparse_indices`,
  `sparse_lengths`): for active rows (`row < num_reqs * draft_width`) with
  `prefix = seq_lens[request] > 0`, computes
  `start = max(prefix - window, 0)` (further clamped by
  `valid_from[req_pool[request]]` when `valid_from` is provided),
  `window_len = max(prefix - start, 0)`, and `length = window_len + draft_width`.
  Indices wrap modulo `ring` for the prefix window followed by the draft block;
  columns `>= length` are set to `-1`. Zero-length or padded rows emit
  `length = 0`, column `0 = 0`, and remaining columns `-1`.
- **Per-token SWA ring slot locations** (`swa_loc`): computes
  `req_pool[request] * ring + (positions[row] % ring)` with floored-modulo
  semantics matching `torch.remainder`.
- **Per-request scalars and ring page table** (`start_pos`, `seqused`,
  `actual_kv`, `page_table`): written once per request by the head row
  (`j == 0`), avoiding concurrent duplicate stores:
  - `start_pos[request] = seq_lens[request]`
  - `seqused[request] = draft_width` if `final_lens[request] > draft_width` else `0`
  - `actual_kv[request] = max(final_lens[request] if live else seq_lens[request], 1)`
  - `page_table[request, q] = req_pool[request] * (ring // page_size) + (q % (ring // page_size))`
    for `request < num_reqs`; rows `>= num_reqs` are left untouched.

## Parameters and return value

| Parameter | Type | Shape / dtype | Default | Description and constraints |
| --- | --- | --- | --- | --- |
| `positions` | `torch.Tensor` | `[T]`, int32 or int64 | Required | Flattened token positions (`T = B * draft_width <= 65535`). |
| `seq_lens` | `torch.Tensor` | `[B]`, int32 or int64 | Required | Per-request prefix lengths. |
| `final_lens` | `torch.Tensor` | `[B]`, int32 or int64 | Required | Per-request final sequence lengths (`prefix + draft_width`). |
| `req_pool` | `torch.Tensor` | `[B]`, int32 or int64 | Required | Per-request state pool slot indices. |
| `start_pos` | `torch.Tensor` | `[>= B]`, `torch.int32` | Required | Contiguous in-place output buffer for per-request start positions. |
| `seqused` | `torch.Tensor` | `[>= B]`, `torch.int32` | Required | Contiguous in-place output buffer for per-request draft query lengths. |
| `actual_kv` | `torch.Tensor` | `[>= B]`, `torch.int32` | Required | Contiguous in-place output buffer for per-request clamped KV lengths (`>= 1`). |
| `sparse_indices` | `torch.Tensor` | `[>= T, 1, W]` or `[>= T, W]`, `torch.int32` | Required | Contiguous in-place output buffer for wrapped SWA sparse KV indices (`W >= window + draft_width`). |
| `sparse_lengths` | `torch.Tensor` | `[>= T, 1]` or `[>= T]`, `torch.int32` | Required | Contiguous in-place output buffer for per-row valid sparse KV lengths. |
| `swa_loc` | `torch.Tensor` | `[>= T]`, `torch.int64` | Required | Contiguous in-place output buffer for per-token SWA ring slot locations. |
| `page_table` | `torch.Tensor` | `[>= B, P]`, `torch.int32` | Required | In-place output buffer with unit last-dim stride (`P > 0`); rows `< num_reqs` are updated. |
| `num_reqs` | `int` | - | Required | Number of active (non-padding) requests (`0 <= num_reqs <= B`). |
| `window` | `int` | - | Required | SWA sliding-window size (`>= 0`). |
| `draft_width` | `int` | - | Required | Number of draft tokens per request (`> 0`). |
| `ring` | `int` | - | Required | Per-request SWA ring capacity in tokens (`> 0`, divisible by `page_size`). |
| `page_size` | `int` | - | Required | KV cache page size in tokens (`> 0`). |
| `valid_from` | `torch.Tensor \| None` | `[pool_cap]`, int32 or int64 | `None` | Optional per-slot earliest valid prefix token index. |
| `impl` | `str` | - | `"auto"` | `"auto"`, `"triton"`, or `"torch_native"`. |

| Return value | Type | Description |
| --- | --- | --- |
| `None` | `None` | All seven output buffers are updated in place. |

## triton backend

Launches a single 1D Triton kernel over `T` programs (`num_warps=4`) with
`do_not_specialize=["RAW_ROWS", "RAW_REQ", "PAGE_STRIDE"]`, compile-time
`HAS_VALID_FROM` specialization, and bitmask fast paths (`IS_POW2_RING` and
`IS_POW2_RING_PAGES`) when `ring` or `ring // page_size` is a power of two.

## torch_native backend

Uses vectorized PyTorch tensor operations to update all seven buffers in place
with identical semantics (supports both CPU and NPU devices).

## Example

```python
import torch
import torch_npu

from sgl_kernel_npu.operators import list_impls
from sgl_kernel_npu.operators.speculative import build_dspark_draft_metadata

bs, draft_width, window, ring, page_size, sparse_width = 4, 4, 8, 64, 16, 128
t = bs * draft_width
pages = ring // page_size

seq_lens = torch.tensor([10, 68, 3, 0], device="npu", dtype=torch.int32)
positions = (
    seq_lens.to(torch.int64).unsqueeze(1)
    + torch.arange(draft_width, device="npu", dtype=torch.int64)
).reshape(-1)
final_lens = seq_lens + draft_width
req_pool = torch.tensor([1, 2, 3, 0], device="npu", dtype=torch.int64)
valid_from = torch.tensor([0, 4, 65, 0, 65], device="npu", dtype=torch.int32)

print(list_impls(build_dspark_draft_metadata))  # ['auto', 'torch_native', 'triton']

def alloc_outputs():
    return dict(
        start_pos=torch.zeros((bs,), device="npu", dtype=torch.int32),
        seqused=torch.zeros((bs,), device="npu", dtype=torch.int32),
        actual_kv=torch.zeros((bs,), device="npu", dtype=torch.int32),
        sparse_indices=torch.zeros((t, 1, sparse_width), device="npu", dtype=torch.int32),
        sparse_lengths=torch.zeros((t, 1), device="npu", dtype=torch.int32),
        swa_loc=torch.zeros((t,), device="npu", dtype=torch.int64),
        page_table=torch.zeros((bs, pages), device="npu", dtype=torch.int32),
    )

common = dict(
    positions=positions,
    seq_lens=seq_lens,
    final_lens=final_lens,
    req_pool=req_pool,
    num_reqs=3,
    window=window,
    draft_width=draft_width,
    ring=ring,
    page_size=page_size,
    valid_from=valid_from,
)
out_triton = alloc_outputs()
out_native = alloc_outputs()
build_dspark_draft_metadata(**common, **out_triton, impl="triton")
build_dspark_draft_metadata(**common, **out_native, impl="torch_native")
for name in out_triton:
    assert torch.equal(out_triton[name], out_native[name])
```
