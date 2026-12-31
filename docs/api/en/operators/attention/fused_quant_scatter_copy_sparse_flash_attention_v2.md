# fused_quant_scatter_copy_sparse_flash_attention_v2

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `ascendc` | Unsupported | Supported |
| `torch_native` | Unsupported | Supported |

## Signature

`auto` selects `ascendc`.

```python
from sgl_kernel_npu.operators.attention import (
    fused_quant_scatter_copy_sparse_flash_attention_v2,
)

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

Stage packed C8 KV for 950DT sparse attention. The operator updates the HBM buffer, attention output, and optional resident extents in place. Each 656-byte KV record contains FP8 E4M3FN NoPE data, BF16 RoPE data, and four FP32 scales. The route reads the caller's destination slots through the HBM block table.

For each group of 128 NoPE values, dequantization converts FP8 to FP32, multiplies by the corresponding FP32 scale with zero offset, and casts to the query dtype (BF16 or FP16) using round-to-nearest, ties-to-even. The AscendC cast uses non-saturating mode. For each selected KV row, the attention score is `scale_value * (q_nope · k_nope + q_rope · k_rope)`. The output is the softmax-weighted sum of the dequantized NoPE values. Supply all six resident-staging tensors together to enable resident staging.

See the [operator contract](../../../../../csrc/attention/fused_quant_scatter_copy_sparse_flash_attention/README.md).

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
- HBM and DRAM block tables are INT32 `[B,P_hbm]` and `[B,P_dram]` with independent positive widths. `P_hbm * 128` and `P_dram` must fit in `uint32`. Each active slot and source ID must map to a valid physical page. TopK slots and source IDs are INT32 `[T,1,2048]` with counts `[T]`. Request lengths, capacities, and miss counts are INT32 `[B]`. Both request miss lists are INT32 `[B,32768]`.
- Resident staging requires all six optional tensors together. Supply INT8 `current[T,656]`, INT64 `positions[T]`, BOOL `current_valid[T]`, and INT32 `request_slots[B]`, `req_to_token[R,S]`, and `resident_end[R]`, with `2 ≤ R ≤ UINT32_MAX` and `1 ≤ S ≤ UINT32_MAX`.

| Return value | Type | Description |
| --- | --- | --- |
| `None` | `NoneType` | Updates `hbm_kv_bytes`, `attention_out`, and any supplied `resident_end` in place. |

## ascendc backend

For native LIM plans, `native_lim_plan=True` allows the source-aware gather path. The AscendC backend launches on the caller's current NPU stream. For cross-stream use, the caller must order accesses and keep the shared tensor storage alive until the operation finishes.

## torch_native backend

The eager PyTorch reference applies the complete request copy plan and computes attention on CPU. It reads `dram_kv_bytes` directly, so it does not require a registered device address.

## Example

```python
import torch

from sgl_kernel_npu.operators.attention import (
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

## validate_fused_fp8_kv_layout

`validate_fused_fp8_kv_layout(*, kv_lora_rank: int, qk_rope_head_dim: int, index_head_dim: int, page_size: int) -> None`

Before allocating the FP8 KV pool on arch35, check the layout required by Copy-SFA and quantized LIM. Copy-SFA requires 512 NoPE and 64 RoPE features, LIM requires 128 index features, and both use 128 tokens per page. The function returns `None` on success and raises `ValueError` on any mismatch.

```python
from sgl_kernel_npu.operators.attention.fused_quant_scatter_copy_sparse_flash_attention_v2 import (
    validate_fused_fp8_kv_layout,
)

validate_fused_fp8_kv_layout(
    kv_lora_rank=512, qk_rope_head_dim=64, index_head_dim=128, page_size=128
)
```
