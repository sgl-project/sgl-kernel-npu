# build_ragged_verify_window_triton

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Supported | Supported |
| `torch_native` | Supported | Supported |
| `tilelang` | Not implemented | Not implemented |
| `ascendc` | Not implemented | Not implemented |

The default `impl="auto"` selects the same implementation as `"triton"`.
Registration does not establish hardware validation; the table records the
currently verified status.

## Signature

```python
from sgl_kernel_npu.operators.speculative import build_ragged_verify_window_triton

def build_ragged_verify_window_triton(
    *,
    verify_lens,
    prefix_lens,
    req_pool_indices,
    req_to_token,
    draft_block_ids,
    draft_tokens,
    padded_total,
    verify_num_draft_tokens,
    impl="auto",
):
    ...
```

## Description

Packs ragged per-request DSpark target-verify windows into flat `int64` NPU
buffers of length `padded_total`. For each request `r`, token offset `0` selects
the anchor token from `draft_block_ids[r, 0]` and offsets `1 .. verify_lens[r] - 1`
select draft tokens from `draft_tokens[r, offset - 1]`. Tail lanes beyond
`sum(verify_lens)` are zero-filled for `positions`, `verify_cache_loc`, and
`verify_ids`, and filled with `-1` for `window_index`.

## Parameters and return value

| Parameter | Type | Shape / dtype | Default | Description and constraints |
| --- | --- | --- | --- | --- |
| `verify_lens` | `torch.Tensor` | `[B]`, int32 or int64 | Required | Per-request verify token count on NPU. |
| `prefix_lens` | `torch.Tensor` | `[B]`, int32 or int64 | Required | Per-request committed prefix length on the same device. |
| `req_pool_indices` | `torch.Tensor` | `[B]`, int32 or int64 | Required | Request pool row indices into `req_to_token`. |
| `req_to_token` | `torch.Tensor` | `[M, S]`, int32 or int64 | Required | Request-to-KV-slot lookup table with unit inner stride. |
| `draft_block_ids` | `torch.Tensor` | `[B, >= 1]`, int32 or int64 | Required | Anchor token IDs in column 0. |
| `draft_tokens` | `torch.Tensor` | `[B, W - 1]`, int32 or int64 | Required | Draft token IDs with unit inner stride when columns > 0. |
| `padded_total` | `int` | - | Required | Padded flat output length (`>= 0`). |
| `verify_num_draft_tokens` | `int` | - | Required | Full per-request verify width `W` (`>= 1`). |
| `impl` | `str` | - | `"auto"` | `"auto"`, `"triton"`, or `"torch_native"`. |

| Return value | Type | Shape / dtype | Description |
| --- | --- | --- | --- |
| `positions` | `torch.Tensor` | `[padded_total]`, `torch.int64` | Packed token positions (`0` on padded tail). |
| `verify_cache_loc` | `torch.Tensor` | `[padded_total]`, `torch.int64` | Packed KV cache slot locations (`0` on padded tail). |
| `verify_ids` | `torch.Tensor` | `[padded_total]`, `torch.int64` | Packed anchor and draft token IDs (`0` on padded tail). |
| `window_index` | `torch.Tensor` | `[padded_total]`, `torch.int64` | Flat index in `[B, W]` (`-1` on padded tail). |

## triton backend

Packs all four output buffers in a single Triton kernel launch using arithmetic
int64 anchor/draft selection for NPU Triton compatibility.

## torch_native backend

Uses `torch.cumsum`, `torch.searchsorted`, and `torch.where` to construct the
exact same four output tensors.
