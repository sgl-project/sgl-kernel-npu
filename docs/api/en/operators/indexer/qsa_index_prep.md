# qsa_index_q_norm_rope_store / qsa_index_k_compress_store / qsa_logical_to_physical

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Supported | Supported |
| `torch_native` | Supported | Supported |

## Signature

```python
from sgl_kernel_npu.operators.indexer import (
    qsa_index_q_norm_rope_store,
    qsa_index_k_compress_store,
    qsa_logical_to_physical,
)

def qsa_index_q_norm_rope_store(
    qk,
    positions,
    cos_sin_cache,
    axis_map,
    weight,
    cache_loc,
    key_state_buffer,
    rope_position_buffer,
    num_q_heads,
    rotary_dim,
    eps,
    is_neox_style,
    q_heads_padded=None,
    out_dtype=None,
    *,
    impl="auto",
):
    ...

def qsa_index_k_compress_store(
    key_state_buffer,
    group_locs,
    rope_position_buffer,
    cos_sin_cache,
    axis_map,
    weight,
    write_locs,
    compressed_k_buffer,
    compress_ratio,
    rotary_dim,
    eps,
    is_neox_style,
    *,
    impl="auto",
):
    ...

def qsa_logical_to_physical(
    logical_indices,
    sequence_ids,
    sequence_lengths,
    table,
    row_req_pool_indices=None,
    *,
    impl="auto",
):
    ...
```

`auto` dispatches to `triton`. `torch_native` is an independent PyTorch reference used for accuracy comparison.

## Description

Fused QSA sparse-indexer preparation and slot-mapping operators, all ACL-Graph capturable with zero host synchronization:

- **`qsa_index_q_norm_rope_store`**: Fuses Q GemmaRMSNorm + 1D/3D (M)RoPE (supporting both NeoX and interleaved styles, `fp32`/`bf16`/`fp16` `cos_sin_cache`) with raw-K and position writes into the pending ring buffers. Also supports `num_q_heads=0` (K-only fused store mode for short/dense sequences where indexer scoring is skipped), returning an empty `[N, 0, D]` tensor without touching `weight` or Q heads.
- **`qsa_index_k_compress_store`**: Fuses pending-ring key gather + FP32 group mean (`compress_ratio` tokens per group) + GemmaRMSNorm + 1D/3D (M)RoPE + in-place store into `compressed_k_buffer`.
- **`qsa_logical_to_physical`**: Bounds-checked logical-to-physical KV slot translation supporting both eager `token_slot_table` (`row_req_pool_indices=None`) and graph-mode `req_to_token` (`row_req_pool_indices` supplied), returning `-1` for out-of-range or negative logical indices.
