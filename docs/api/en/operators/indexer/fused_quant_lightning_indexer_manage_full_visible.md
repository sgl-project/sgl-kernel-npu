# fused_quant_lightning_indexer_manage_full_visible

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `ascendc` | Unsupported | Unverified |
| `torch_native` | Unsupported | Supported |

Ascend 950 is the device target. The 3510 wheel build and Meta dispatch passed.

## Signature

`auto` selects `ascendc`.

```python
from sgl_kernel_npu.operators.indexer.fused_quant_lightning_indexer_manage_full_visible import (
    fused_quant_lightning_indexer_manage_full_visible,
)

def fused_quant_lightning_indexer_manage_full_visible(
    query,
    weights,
    key,
    query_scale,
    key_scale,
    block_table,
    query_ends,
    lengths,
    cache_tokens,
    request_state,
    pool_entries,
    slot_pool,
    topk_sources,
    topk_slots,
    topk_miss_counts,
    miss_sources,
    miss_slots,
    miss_counts,
    *,
    impl="auto",
) -> None: ...
```

## Description

Compute causal TopK from FP8 index keys, update the resident slot map, and publish one copy plan per request on Ascend950. Inputs use TND query rows and page-128 index keys. The operator writes the slot map, TopK routes, and miss outputs in place.

The score for a query row and a candidate key is the key scale times the sum over heads of the positive FP8 dot product multiplied by the head weight and query scale. LIM ranks the BF16-rounded scores within the causal prefix.

See the [operator contract](../../../../../csrc/attention/fused_quant_lightning_indexer_manage/README.md).

## Parameters and return value

| Parameter | Description |
| --- | --- |
| `query`, `weights`, `query_scale` | TND FP8 queries, per-head weights, and query scales. |
| `key`, `key_scale`, `block_table` | Page-128 FP8 index keys, scales, and the physical page table. |
| `query_ends`, `lengths` | Cumulative query ends and final causal KV lengths by request. |
| `cache_tokens`, `request_state`, `pool_entries` | Page-aligned capacities, residency states, and slot-map rows by request. |
| `slot_pool` | In-place INT32 source-to-slot map. Keep it live across graph replay. |
| `topk_sources`, `topk_slots`, `topk_miss_counts` | Per-query TopK source IDs, HBM slots, and ordinary miss counts. |
| `miss_sources`, `miss_slots`, `miss_counts` | Per-request copy plan and valid count, including retained current rows that need refresh. |
| `impl` | Backend selector. The default is auto. |

AscendC requires all tensors on the same NPU. For `B` requests and `T` query rows, `B > 0`, `B ≤ T ≤ 14B`, and `T ≤ UINT32_MAX`.

- `query` is contiguous FP8 E4M3FN `[T,H,128]`, with `H` equal to 32 or 64. `query_scale` is contiguous FP32 `[T,H]`. BF16 `weights[T,H]` has head stride 1 and row stride of at least `H`.
- `key` is FP8 E4M3FN `[K,128,1,128]` and `key_scale` is FP32 `[K,128,1]`, with `K > 0`. Within a block, keys have token stride 128 and feature stride 1, and scales have token stride 1. The block strides may include padding and must be at least 16384 and 128 elements respectively. Both block strides and the weight row stride must fit in `uint32`.
- All metadata and outputs are contiguous INT32. For `block_table[B,P]`, `1 ≤ P ≤ 16384`. The slot map has shape `[R,128P]`, with `3 ≤ R ≤ UINT32_MAX`. Request vectors have shape `[B]`.
- TopK IDs and slots have shape `[T,2048]` with counts `[T]`. Request miss IDs and slots have shape `[B,32768]` with counts `[B]`.

| Return value | Type | Description |
| --- | --- | --- |
| `None` | `NoneType` | Updates `slot_pool` and the TopK and miss output tensors in place. |

## ascendc backend

Uses a fused FP8 score, TopK and slot-management kernel. The AscendC backend launches on the caller's current NPU stream. For cross-stream use, the caller must order accesses and keep the shared tensor storage alive until the operation finishes.

## torch_native backend

The eager PyTorch reference computes the scores and updates the residency plan on CPU. It uses a deterministic order for equal scores. Filler tokens and replacement slots can differ from AscendC while the copy plan and slot map remain consistent.

## Example

```python
import torch

from sgl_kernel_npu.operators.indexer.fused_quant_lightning_indexer_manage_full_visible import (
    fused_quant_lightning_indexer_manage_full_visible,
)

impl = "torch_native"  # Use "ascendc" with device="npu" to run the kernel.
device = "cpu"
def ids(values):
    return torch.tensor(values, dtype=torch.int32, device=device)

query = torch.ones((1, 32, 128), device=device).to(torch.float8_e4m3fn)
weights = torch.ones((1, 32), dtype=torch.bfloat16, device=device)
keys = torch.ones((1, 128, 1, 128), device=device).to(torch.float8_e4m3fn)
query_scale = torch.ones((1, 32), device=device)
key_scale = torch.ones((1, 128, 1), device=device)
pool = ids([[-1] * 128] * 3)
topk_sources = ids([[-1] * 2048])
topk_slots = torch.empty_like(topk_sources)
route_misses = ids([0])
miss_sources = ids([[-1] * 32768])
miss_slots = torch.empty_like(miss_sources)
miss_counts = ids([0])
fused_quant_lightning_indexer_manage_full_visible(
    query, weights, keys, query_scale, key_scale, ids([[0]]),
    ids([1]), ids([16]), ids([0]), ids([-3]), ids([1]), pool,
    topk_sources, topk_slots, route_misses, miss_sources, miss_slots, miss_counts,
    impl=impl,
)
assert set(topk_slots[0, :16].tolist()) == set(range(16))
```
