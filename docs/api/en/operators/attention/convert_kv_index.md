# convert_kv_index

## Hardware support

| impl | arch22 | arch35 |
| --- | --- | --- |
| `tilelang` | Unsupported | Supported |
| `torch_native` | Unsupported | Supported |

`impl="auto"` prefers `tilelang` on arch35 when the TileLang-Ascend toolchain is ready, and falls back to `torch_native` when TileLang is unavailable or disabled with `SGL_NPU_DISABLE_TILELANG=1`. On arch22, all implementations raise `UnsupportedGenerationError`. Tests require arch35 with CANN 9.3.x.

## Signature

```python
from sgl_kernel_npu.operators.attention import convert_kv_index


def convert_kv_index(
    topk_idxs,
    block_size,
    context_lens,
    block_tables,
    *,
    impl="auto",
):
    ...
```

## Description

Maps logical top-k token indices to physical KV-cache slots in place. For `topk_idxs[b, s, :]`, a position `i < context_lens[b, s]` has logical index `logical_idx = topk_idxs[b, s, i]` and becomes `block_tables[b, logical_idx // block_size] * block_size + (logical_idx % block_size)`; positions at or beyond `context_lens[b, s]` are written as `-1`. `topk_idxs` is modified in place and the function returns `None`.

## Parameters and return value

All tensors must be on the same NPU device.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `topk_idxs` | Tensor | Required | Contiguous int32 `[bsz, seqlen_q, topk_tokens]`, remapped in place; positions at or beyond `context_lens` or invalid positions become `-1`. |
| `block_size` | int | Required | Positive page size. |
| `context_lens` | Tensor | Required | Contiguous int32 `[bsz, seqlen_q]` valid lengths. |
| `block_tables` | Tensor | Required | Contiguous int32 `[bsz, max_num_blocks]` logical-to-physical page tables. |
| `impl` | str | `"auto"` | Keyword-only: `auto`, `tilelang`, or `torch_native`. |

| Return | Type | Description |
| --- | --- | --- |
| result | None | Updates `topk_idxs` in place. |

## tilelang backend

- Available only on arch35; generates a vectorized index-conversion kernel.
- Supports NPU graph capture and replay after in-place updates to `context_lens` or `block_tables`.
- Explicit `impl="tilelang"` raises `UnsupportedGenerationError` on arch22 and `RuntimeError` when the toolchain is unavailable.
- Invalid metadata (nonpositive `block_size`, mismatched dtype/shape/contiguity/device, etc.) raises `ValueError`.

## torch_native backend

- Independent pure-PyTorch reference with no `tile_kernels` dependency; available only on arch35.
- Computes the mapping and copies it back into `topk_idxs`, preserving the in-place API contract.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.attention import convert_kv_index

topk_idxs = torch.tensor(
    [[[0, 1, 2, 5]]], device="npu", dtype=torch.int32
)
context_lens = torch.tensor([[4]], device="npu", dtype=torch.int32)
block_tables = torch.tensor(
    [[3, 7, 0, 0]], device="npu", dtype=torch.int32
)
convert_kv_index(topk_idxs, 2, context_lens, block_tables)
# topk_idxs -> [[[6, 7, 14, 15]]]; entries >= context_lens become -1
```
