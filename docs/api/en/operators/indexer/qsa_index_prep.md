# qsa_index_q_norm_rope_store / qsa_index_k_compress_store / qsa_logical_to_physical

## Hardware support

| impl | arch22 | arch35 |
| --- | --- | --- |
| `triton` / `auto` | Supported | Supported |
| `torch_native` | Supported | Supported |

## Signature

`auto` → `triton`.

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
    query_positions=None,
    dense_prefix_limit=0,
    block_compress_ratio=1,
    impl="auto",
):
    ...
```

## Description

Fused QSA sparse-indexer preparation and logical-to-physical slot-mapping operators. All tensors reside on the same NPU and the default `triton` backend is ACL-Graph capturable with zero host synchronization.

### qsa_index_q_norm_rope_store

Fuses Q split + GemmaRMSNorm (`1 + weight` scaling) + 1D/3D (M)RoPE (NeoX or interleaved, `fp32`/`bf16`/`fp16` `cos_sin_cache`) with in-place raw-K and 3-axis RoPE position writes into the pending ring buffers (`key_state_buffer[cache_loc]` and `rope_position_buffer[cache_loc]`). When `num_q_heads == 0`, runs the K-only fused pending-ring store path and returns an empty `[N, 0, D]` tensor without computing Q projections.

### qsa_index_k_compress_store

Fuses pending-ring key gather (`compress_ratio` tokens per group) + FP32 group mean + GemmaRMSNorm + 1D/3D (M)RoPE (using positions stored at `group_locs[:, 0]`) + in-place write into `compressed_k_buffer[write_locs]`.

### qsa_logical_to_physical

Translates logical token (or block) indices into physical KV cache slots with bounds checking against `sequence_lengths`, outputting `-1` for negative or out-of-range indices. Supports both eager `token_slot_table` (`row_req_pool_indices=None`) and graph-mode `req_to_token` (`row_req_pool_indices` supplied). When `block_compress_ratio > 1`, fuses block-to-token expansion and incomplete tail tokens with physical slot lookup.

## Parameters and return value

### qsa_index_q_norm_rope_store

| Parameter | Type | Shape / dtype | Default | Constraints |
| --- | --- | --- | --- | --- |
| `qk` | Tensor | `[N, >= (H+1)*D]`, BF16/FP16 | required | NPU; non-contiguous inputs are copied before launch; `H = num_q_heads`, `D = weight.shape[0]`. |
| `positions` | Tensor | `[N]`, `[1, N]`, or `[3, N]`, int32/int64 | required | Same NPU; 1D is broadcast across all 3 RoPE axes. |
| `cos_sin_cache` | Tensor | `[Cap, >= rotary_dim]`, FP32/BF16/FP16 | required | Same NPU; first `rotary_dim // 2` cols are `cos`, next `rotary_dim // 2` are `sin`; wider rows use `stride(0)`. |
| `axis_map` | Tensor | `[>= rotary_dim // 2]`, int32/int64 | required | Same NPU; axis IDs in `{0, 1, 2}` per rotary pair. |
| `weight` | Tensor | `[D]`, BF16/FP16/FP32 | required | Same NPU; 1D GemmaRMSNorm weight (`1 + weight`), defines `head_dim = D`. |
| `cache_loc` | Tensor | `[N]`, int32/int64 | required | Same NPU; destination slot indices in `[0, slots)`. |
| `key_state_buffer` | Tensor | `[slots, D]`, BF16/FP16 | required | Same NPU; in-place output, 2D row-contiguous (`stride(1) == 1`) with exact width `D`. |
| `rope_position_buffer` | Tensor | `[slots, 3]`, int32/int64 | required | Same NPU; in-place output, contiguous with exact shape `[key_state_buffer.shape[0], 3]`. |
| `num_q_heads` | int | — | required | `>= 0`; `0` selects K-only pending-ring store mode. |
| `rotary_dim` | int | — | required | Even integer with `0 < rotary_dim <= D` (when `num_q_heads > 0`). |
| `eps` | float | — | required | Positive GemmaRMSNorm epsilon. |
| `is_neox_style` | bool | — | required | `True` for NeoX split-half RoPE, `False` for interleaved RoPE. |
| `q_heads_padded` | int or None | — | `None` | If set, `>= num_q_heads`; extra heads are zero-padded. `None` defaults to `num_q_heads`. |
| `out_dtype` | dtype or None | — | `None` | Output Q dtype (`None` uses `qk.dtype`). `triton` requires `out_dtype == qk.dtype` when `num_q_heads > 0`. |
| `impl` | str | — | `"auto"` | Keyword-only: `auto`, `triton`, `torch_native`. |

| Return | Type | Shape | Dtype | Device / layout |
| --- | --- | --- | --- | --- |
| `q_out` | Tensor | `[N, q_heads_padded, D]` (or `[N, 0, D]` if `num_q_heads == 0`) | `out_dtype` | Input NPU; contiguous, newly allocated. `key_state_buffer` and `rope_position_buffer` are updated in place. |

### qsa_index_k_compress_store

| Parameter | Type | Shape / dtype | Default | Constraints |
| --- | --- | --- | --- | --- |
| `key_state_buffer` | Tensor | `[slots, D]`, BF16/FP16 | required | NPU; 2D row-contiguous (`stride(1) == 1`) with exact width `D = weight.shape[0]`. |
| `group_locs` | Tensor | `[G, compress_ratio]`, int32/int64 | required | Same NPU; slot indices in `[0, slots)`; `group_locs[:, 0]` indexes `rope_position_buffer`. |
| `rope_position_buffer` | Tensor | `[slots, 3]`, int32/int64 | required | Same NPU; exact shape `[key_state_buffer.shape[0], 3]`. |
| `cos_sin_cache` | Tensor | `[Cap, >= rotary_dim]`, FP32/BF16/FP16 | required | Same NPU; wider rows use `stride(0)`. |
| `axis_map` | Tensor | `[>= rotary_dim // 2]`, int32/int64 | required | Same NPU; axis IDs in `{0, 1, 2}` per rotary pair. |
| `weight` | Tensor | `[D]`, BF16/FP16/FP32 | required | Same NPU; 1D GemmaRMSNorm weight (`1 + weight`), defines `head_dim = D`. |
| `write_locs` | Tensor | `[G]`, int32/int64 | required | Same NPU; destination slot indices in `compressed_k_buffer`. |
| `compressed_k_buffer` | Tensor | `[comp_slots, D]`, same dtype as `key_state_buffer` | required | Same NPU; in-place output, 2D row-contiguous (`stride(1) == 1`) with exact width `D`. |
| `compress_ratio` | int | — | required | Group size `>= 2`. |
| `rotary_dim` | int | — | required | Even integer with `0 < rotary_dim <= D`. |
| `eps` | float | — | required | Positive GemmaRMSNorm epsilon. |
| `is_neox_style` | bool | — | required | `True` for NeoX split-half RoPE, `False` for interleaved RoPE. |
| `impl` | str | — | `"auto"` | Keyword-only: `auto`, `triton`, `torch_native`. |

| Return | Type | Shape | Dtype | Device / layout |
| --- | --- | --- | --- | --- |
| `None` | NoneType | — | — | Updates `compressed_k_buffer[write_locs]` in place. |

### qsa_logical_to_physical

| Parameter | Type | Shape / dtype | Default | Constraints |
| --- | --- | --- | --- | --- |
| `logical_indices` | Tensor | `[R, C]`, int32/int64 | required | NPU; logical token IDs (`block_compress_ratio == 1`) or compressed block IDs (`> 1`). |
| `sequence_ids` | Tensor | `[R]`, int32/int64 | required | Same NPU; maps each row to its sequence entry in `sequence_lengths`. |
| `sequence_lengths` | Tensor | `[S]`, int32/int64 | required | Same NPU; valid logical length per sequence. |
| `table` | Tensor | `[table_rows, table_cols]`, int32/int64 | required | Same NPU; physical KV slot table (`token_slot_table` or `req_to_token`). |
| `row_req_pool_indices` | Tensor or None | `[S]`, int32/int64 | `None` | Same NPU; maps sequence IDs to `table` rows when using `req_to_token`. |
| `query_positions` | Tensor or None | `[>= R]`, int32/int64 | `None` | Keyword-only; same NPU. Required when `block_compress_ratio > 1`; enables dense prefix path when `dense_prefix_limit > 0`. |
| `dense_prefix_limit` | int | — | `0` | Keyword-only; rows with `seq_len <= dense_prefix_limit` and `seq_len <= table_cols` use contiguous dense prefix copy when `query_positions` is given. |
| `block_compress_ratio` | int | — | `1` | Keyword-only; `>= 1`. Values `> 1` fuse block expansion + tail tokens with slot lookup. |
| `impl` | str | — | `"auto"` | Keyword-only: `auto`, `triton`, `torch_native`. |

| Return | Type | Shape | Dtype | Device / layout |
| --- | --- | --- | --- | --- |
| `output` | Tensor | `[R, C]` (or `[R, C*ratio + ratio - 1]` if `block_compress_ratio > 1`) | `int32` | Input NPU; contiguous, newly allocated; invalid or out-of-range slots are `-1`. |

## triton

Default implementation. Checks input shapes, dtypes, strides, and buffer dimensions before launching vector-core-bounded persistent Triton kernels. Supports ACL Graph capture and replay without host synchronization. On Triton-Ascend `< 3.3` (arch22 / CANN 9.1.0), interleaved RoPE (`is_neox_style=False`) with non-power-of-2 `rotary_dim // 2` delegates to `torch_native` to avoid a compiler pass limitation. When `block_compress_ratio > 1`, `qsa_logical_to_physical` emits the exact same multiset of physical slots per row as `expand_qsa_blocks` followed by slot lookup, grouping intra-block offsets contiguously for vector store efficiency.

## torch_native

Independent PyTorch reference implementation for accuracy verification outside graph capture. Select explicitly with `impl="torch_native"`.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.indexer import (
    qsa_index_k_compress_store,
    qsa_index_q_norm_rope_store,
    qsa_logical_to_physical,
)

num_tokens, num_q_heads, head_dim, rotary_dim, slots = 4, 4, 128, 64, 16
qk = torch.randn(num_tokens, (num_q_heads + 1) * head_dim, device="npu", dtype=torch.bfloat16)
positions = torch.arange(num_tokens, device="npu", dtype=torch.int64)
cos_sin = torch.randn(64, rotary_dim, device="npu", dtype=torch.float32)
axis_map = torch.zeros(rotary_dim // 2, device="npu", dtype=torch.int32)
weight = torch.zeros(head_dim, device="npu", dtype=torch.bfloat16)
cache_loc = torch.arange(num_tokens, device="npu", dtype=torch.int32)
key_buf = torch.zeros(slots, head_dim, device="npu", dtype=torch.bfloat16)
rope_buf = torch.zeros(slots, 3, device="npu", dtype=torch.int64)

q_out = qsa_index_q_norm_rope_store(
    qk, positions, cos_sin, axis_map, weight, cache_loc, key_buf, rope_buf,
    num_q_heads, rotary_dim, 1e-6, True, impl="auto",
)

comp_buf = torch.zeros(slots, head_dim, device="npu", dtype=torch.bfloat16)
group_locs = torch.arange(4, device="npu", dtype=torch.int32).view(1, 4)
write_locs = torch.zeros(1, device="npu", dtype=torch.int32)
qsa_index_k_compress_store(
    key_buf, group_locs, rope_buf, cos_sin, axis_map, weight, write_locs, comp_buf,
    4, rotary_dim, 1e-6, True, impl="auto",
)

logical = torch.tensor([[0, 1, 2, -1]], device="npu", dtype=torch.int32)
seq_ids = torch.zeros(1, device="npu", dtype=torch.int32)
seq_lens = torch.tensor([3], device="npu", dtype=torch.int32)
table = torch.arange(16, device="npu", dtype=torch.int32).view(1, 16)
physical = qsa_logical_to_physical(logical, seq_ids, seq_lens, table, impl="auto")
```
