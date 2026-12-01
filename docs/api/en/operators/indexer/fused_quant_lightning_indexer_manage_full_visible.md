# fused_quant_lightning_indexer_manage_full_visible

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `ascendc` | Unsupported | Unverified |
| `torch_native` | Unsupported | Supported |

Ascend 950 is the device target. The 3510 wheel build and Meta dispatch passed.

## Signature

```python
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

`auto` selects `ascendc`. `torch_native` runs an eager PyTorch reference on CPU. It uses a deterministic order for equal scores and can choose different filler tokens or replacement slots from the kernel. The copy plan and slot map describe the same resulting allocation.

See the [operator contract](../../../../../csrc/attention/fused_quant_lightning_indexer_manage/README.md).

The AscendC backend launches on the caller's current NPU stream. For cross-stream use, the caller must order accesses and keep the shared tensor storage alive until the operation finishes.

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

AscendC requires contiguous FP8 E4M3FN query rows with TND shape [T,H,128] and H equal to 32 or 64. For B requests, B ≤ T ≤ 14B. Weights are BF16 and scales are FP32. Metadata and output tensors are contiguous INT32 on the query device.

Returns `None`. The operation updates the supplied output tensors in place.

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
