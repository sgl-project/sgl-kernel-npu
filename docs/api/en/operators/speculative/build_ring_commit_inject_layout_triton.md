# build_ring_commit_inject_layout_triton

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
from sgl_kernel_npu.operators.speculative import build_ring_commit_inject_layout_triton

def build_ring_commit_inject_layout_triton(
    *,
    commit_lens,
    stride,
    ring_stride,
    req_pool_indices=None,
    prefix_lens=None,
    block_pos_offsets=None,
    state_slots=None,
    positions=None,
    impl="auto",
):
    ...
```

## Description

Computes per-request sliding-window attention (SWA) ring commit-inject slot
locations (`swa_loc`) and token positions for DSpark speculative verification in
a single fused Triton launch. For each flat lane `i = r * stride + c`:

- Uncommitted lanes (`c >= commit_lens[r]`) are masked to `swa_loc[i] = -1`.
- Committed lanes compute `slot * ring_stride + (pos % ring_stride)` using
  floored modulo semantics matching `torch.remainder` (including negative
  sentinel positions).

Supports two mutually exclusive modes:

- **Standard mode** (`positions is None`): pass `req_pool_indices`,
  `prefix_lens`, and `block_pos_offsets` to derive
  `pos = prefix_lens[r] + block_pos_offsets[c]` and output both `swa_loc`
  (`torch.int32`) and `positions` (`torch.int64`).
- **Precomputed mode** (`positions is not None`): pass staged per-token
  `positions` and `state_slots` (leaving `req_pool_indices`, `prefix_lens`, and
  `block_pos_offsets` as `None`) to compute `swa_loc` (`torch.int32`) directly
  without rewriting `positions`.

## Parameters and return value

| Parameter | Type | Shape / dtype | Default | Description and constraints |
| --- | --- | --- | --- | --- |
| `commit_lens` | `torch.Tensor` | `[B]`, int32 or int64 | Required | Per-request committed token count on NPU. |
| `stride` | `int` | - | Required | Per-request verify/commit window width (`>= 0`). |
| `ring_stride` | `int` | - | Required | Per-request SWA ring capacity (`> 0`). |
| `req_pool_indices` | `torch.Tensor \| None` | `[B]`, int32 or int64 | `None` | Per-request state slot indices (standard mode only). |
| `prefix_lens` | `torch.Tensor \| None` | `[B]`, int32 or int64 | `None` | Per-request committed prefix lengths (standard mode only). |
| `block_pos_offsets` | `torch.Tensor \| None` | `[>= stride]`, int32 or int64 | `None` | Per-column position offsets (standard mode only). |
| `state_slots` | `torch.Tensor \| None` | `[B * stride]`, int32 or int64 | `None` | Flattened per-token state slot indices (precomputed mode only). |
| `positions` | `torch.Tensor \| None` | `[B * stride]`, int32 or int64 | `None` | Flattened precomputed per-token positions (precomputed mode only). |
| `impl` | `str` | - | `"auto"` | `"auto"`, `"triton"`, or `"torch_native"`. |

| Return value | Type | Shape / dtype | Description |
| --- | --- | --- | --- |
| `swa_loc` | `torch.Tensor` | `[B * stride]`, `torch.int32` | Ring KV slot index per token (`-1` for uncommitted lanes). |
| `positions` | `torch.Tensor` | `[B * stride]`, `torch.int64` (standard) or input dtype (precomputed) | Flattened token positions (`prefix_lens[r] + block_pos_offsets[c]` in standard mode, or the input `positions` tensor in precomputed mode). |

## triton backend

Fuses `arange`, `broadcast`, `mul`, `remainder`, `add`, `lt`, `fill`, `where`,
and `cast` into a single 2D-tiled `AI_VECTOR_CORE` Triton kernel launch with
`do_not_specialize=["ring_stride", "stride", "bs"]`, compile-time
`PRECOMPUTED_POSITIONS` specialization, and a bitmask fast path (`IS_POW2_RING`)
for power-of-two `ring_stride`.

## torch_native backend

Uses `torch.remainder`, `torch.arange`, and `torch.where` to compute the exact
same `(swa_loc, positions)` pair.

## Example

```python
import torch
import torch_npu

from sgl_kernel_npu.operators import list_impls
from sgl_kernel_npu.operators.speculative import build_ring_commit_inject_layout_triton

req_pool_indices = torch.tensor([1, 3], device="npu", dtype=torch.int32)
prefix_lens = torch.tensor([62, 128], device="npu", dtype=torch.int32)
block_pos_offsets = torch.arange(6, device="npu", dtype=torch.int32)
commit_lens = torch.tensor([4, 2], device="npu", dtype=torch.int32)

print(list_impls(build_ring_commit_inject_layout_triton))  # ['auto', 'torch_native', 'triton']
common = dict(
    req_pool_indices=req_pool_indices,
    prefix_lens=prefix_lens,
    block_pos_offsets=block_pos_offsets,
    commit_lens=commit_lens,
    stride=6,
    ring_stride=64,
)
out_default = build_ring_commit_inject_layout_triton(**common)
out_triton = build_ring_commit_inject_layout_triton(**common, impl="triton")
out_native = build_ring_commit_inject_layout_triton(**common, impl="torch_native")
for d, t, n in zip(out_default, out_triton, out_native):
    assert torch.equal(d, t) and torch.equal(t, n)
```
