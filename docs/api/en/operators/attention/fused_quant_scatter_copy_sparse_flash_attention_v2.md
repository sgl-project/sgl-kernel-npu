# fused_quant_scatter_copy_sparse_flash_attention_v2

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `ascendc` | Unsupported | Unverified |
| `torch_native` | Unsupported | Supported |

Ascend 950 is the device target. The 3510 wheel build and Meta dispatch passed.

## Signature

```python
def fused_quant_scatter_copy_sparse_flash_attention_v2(
    query_nope,
    query_rope,
    hbm_kv_bytes,
    dram_kv_bytes,
    dram_kv_dev_ptr,
    hbm_block_table,
    dram_block_table,
    topk_dst_slots,
    topk_src_ids,
    topk_miss_counts,
    actual_seq_lengths_query,
    actual_seq_lengths_kv,
    num_cache_tokens,
    miss_src_ids,
    miss_dst_slots,
    miss_counts,
    scale_value,
    attention_out,
    *,
    current=None,
    positions=None,
    current_valid=None,
    request_slots=None,
    req_to_token=None,
    resident_end=None,
    native_lim_plan=False,
    impl="auto",
) -> None: ...
```

## Description

Stage packed C8 KV for Ascend950 sparse attention. The operator updates the HBM buffer, attention output, and optional resident extents in place. Each 656-byte KV record contains FP8 NoPE data, BF16 RoPE data, and four FP32 scales. The route reads the caller's destination slots through the HBM block table.

`auto` selects `ascendc`. `torch_native` applies the complete request copy plan and evaluates attention on CPU. It reads `dram_kv_bytes` directly. The six optional resident-staging tensors must be supplied together.

See the [operator contract](../../../../../csrc/attention/fused_quant_scatter_copy_sparse_flash_attention/README.md).

The AscendC backend launches on the caller's current NPU stream. For cross-stream use, the caller must order accesses and keep the shared tensor storage alive until the operation finishes.

## Parameters and return value

| Parameter | Description |
| --- | --- |
| `query_nope`, `query_rope` | BF16 or FP16 query tensors with shapes [T,H,512] and [T,H,64]. |
| `hbm_kv_bytes`, `dram_kv_bytes`, `dram_kv_dev_ptr` | Packed KV buffers with shape [pages,128,1,656], and the device-visible address of registered Host storage for AscendC. |
| `hbm_block_table`, `dram_block_table` | Tables mapping logical KV pages to physical pages. |
| `topk_dst_slots`, `topk_src_ids`, `topk_miss_counts` | Per-query destination slots, source IDs, and miss counts. |
| `actual_seq_lengths_query`, `actual_seq_lengths_kv`, `num_cache_tokens` | Cumulative query ends, KV scheduling lengths, and exposed cache capacities. |
| `miss_src_ids`, `miss_dst_slots`, `miss_counts` | Per-request source and destination lists of shape [B,32768] and their valid counts. |
| `scale_value`, `attention_out` | Attention scale and caller-allocated output of shape [T,H,512]. |
| `current`, `positions`, `current_valid`, `request_slots`, `req_to_token`, `resident_end` | Optional resident staging inputs and in-place extent. Supply all six together. |
| `native_lim_plan` | Enable for native LIM plans with ordinary misses followed by refresh entries. |
| `impl` | Backend selector. The default is auto. |

AscendC requires contiguous tensors. All tensors reside on the query NPU except `dram_kv_bytes`, which may also use registered CPU storage. Pass a positive device-visible `dram_kv_dev_ptr` for the DRAM buffer.

- Both queries and `attention_out` share the same BF16 or FP16 dtype. `H` is 8, 16, 32, 64, or 128. For `B > 0` requests, `B ≤ T ≤ 16B`. Both KV buffers are INT8, with a positive number of physical pages. The row count `T` and physical page counts must fit in `uint32`. `scale_value` must be finite when converted to FP32.
- Both block tables are INT32 `[B,P]`, each with 1–2048 columns. TopK slots and source IDs are INT32 `[T,1,2048]` with counts `[T]`. Request lengths, capacities, and miss counts are INT32 `[B]`. Both request miss lists are INT32 `[B,32768]`.
- Resident staging requires all six optional tensors together. Supply INT8 `current[T,656]`, INT64 `positions[T]`, BOOL `current_valid[T]`, and INT32 `request_slots[B]`, `req_to_token[R,S]`, and `resident_end[R]`, with `2 ≤ R ≤ UINT32_MAX` and `1 ≤ S ≤ UINT32_MAX`.

Returns `None`. The operation updates the supplied output tensors in place.

## Example

```python
import torch

from sgl_kernel_npu.operators.attention.fused_quant_scatter_copy_sparse_flash_attention_v2 import (
    fused_quant_scatter_copy_sparse_flash_attention_v2,
)

impl = "torch_native"  # Use "ascendc" with device="npu" to run the kernel.
device = "cpu"
def ids(values):
    return torch.tensor(values, dtype=torch.int32, device=device)

query = torch.zeros((1, 8, 512), dtype=torch.bfloat16, device=device)
rope = torch.zeros((1, 8, 64), dtype=query.dtype, device=device)
hbm = torch.zeros((1, 128, 1, 656), dtype=torch.int8, device=device)
host = hbm.clone()
slots = ids([[[0] + [-1] * 2047]])
empty_plan = ids([[-1] * 32768])
result = torch.empty_like(query)
fused_quant_scatter_copy_sparse_flash_attention_v2(
    query, rope, hbm, host, host.data_ptr(), ids([[0]]), ids([[0]]),
    slots, slots, ids([0]), ids([1]), ids([1]), ids([0]),
    empty_plan, empty_plan, ids([0]), 576**-0.5, result,
    impl=impl,
)
assert result.shape == (1, 8, 512)
```
