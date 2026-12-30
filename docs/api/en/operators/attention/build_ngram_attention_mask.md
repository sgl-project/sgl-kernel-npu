# build_ngram_attention_mask

## Hardware support

| impl | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Supported | Supported |
| `torch_native` | Supported | Supported |

## Signature

`auto` selects `triton`; both backends are registered without architecture restriction. All tensors use the same NPU.

```python
from sgl_kernel_npu.operators.attention import build_ngram_attention_mask

def build_ngram_attention_mask(tree_mask, prefix_lens, draft_token_num, padded_kv_len, *, out=None, impl="auto"): ...
```

## Description

Build a paged FIA mask where `True` blocks attention. For batch row `b` with prefix length `p = prefix_lens[b]`, query node `q` can attend to key `k` when `k < p` or when `p <= k < p + D` and `tree_mask[b, q, k - p]` is `True`. Every other key is masked, including unused tail slots.

## Parameters and return value

| Parameter | Type, shape and constraints |
| --- | --- |
| `tree_mask` | Contiguous bool `[B,D,D]` or `[B*D*D]`; `True` marks an ancestor, including the node itself. |
| `prefix_lens` | Contiguous int32/int64 `[B]`; nonnegative visible prefix lengths. |
| `draft_token_num` | Positive int `D`; tree width including the root. |
| `padded_kv_len` | int; padded key width, at least max prefix + `D` for a nonempty batch. |
| `out` | Optional contiguous bool `[B,1,D,padded_kv_len]` on the input device. It must not overlap either input. Defaults to `None`, which creates an output buffer. |
| `impl` | str; `auto`, `triton`, or `torch_native` (default `auto`). |

| Return value | Type and meaning |
| --- | --- |
| mask | Bool `[B,1,D,padded_kv_len]` on the device of `tree_mask`. Returns the supplied `out` after writing into it. |

## triton backend

Expands the compact tree into a blocked mask in a single launch. `out` lets the caller reuse buffer storage across launches. The padded key width is passed at runtime.

## torch_native backend

Independent PyTorch reference implementation.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.attention import build_ngram_attention_mask

device = "npu"
mask = torch.tensor([[[1, 0], [1, 1]]], dtype=torch.bool, device=device)
lens = torch.tensor([3], dtype=torch.int32, device=device)
out = torch.empty((1, 1, 2, 5), dtype=torch.bool, device=device)
build_ngram_attention_mask(mask, lens, 2, 5, out=out, impl="triton")
```
