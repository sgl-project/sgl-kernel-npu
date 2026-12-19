# build_uniform_verify_window

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Supported | Not verified |
| `torch_native` | Supported | Not verified |

## Signature

```python
from sgl_kernel_npu.operators.speculative import build_uniform_verify_window

build_uniform_verify_window(req_pool_indices, req_to_token, prefix_lens, bonus_tokens, *, positions_out, anchor_out, impl="auto")
```

## Description

Prepare a fixed-width window before drafting. Unlike ragged verification, the draft tokens are not known yet. For request `i` and column `j`, write `prefix_lens[i] + j` to `positions_out[i, j]`, gather the corresponding virtual cache slot from the selected request row, and copy `bonus_tokens[i]` to `anchor_out[i, 0]`. Leave the other draft columns unchanged. This operation does not translate virtual slots to physical pages.

## Parameters and return values

All tensors reside on one device. The output matrices have positive column strides, disjoint rows, and separate storage from each other and the inputs. Read-only inputs may be strided.

| Parameter | Type and shape | Meaning |
| --- | --- | --- |
| `req_pool_indices` | int32/int64 `[B]` | Request rows. |
| `req_to_token` | int32 `[R, S]` | Nonempty virtual slot table. |
| `prefix_lens` | int32/int64 `[B]` | First verify position in each row. |
| `bonus_tokens` | int32/int64 `[B]` | Draft anchors. |
| `positions_out` | int64 `[B, W]` | Writable positions, `1 <= W <= 64`. |
| `anchor_out` | int64 `[B, D]` | Draft buffer, `D >= 1`, independent of `W`. |
| `impl` | str | `auto` selects `triton`. `torch_native` selects the reference. |

Returns a contiguous int32 vector `[B * W]` in request-major order. Invalid rows or columns yield slot zero, without clipping the reported positions.

## Example

```python
import torch
from sgl_kernel_npu.operators.speculative import build_uniform_verify_window

table = torch.tensor([[8, 9, 10]], dtype=torch.int32, device="npu")
positions = table.new_empty((1, 2), dtype=torch.int64)
anchors = positions.new_full((1, 3), -1)
slots = build_uniform_verify_window(
    table.new_tensor([0]), table, table.new_tensor([1]), table.new_tensor([42]),
    positions_out=positions, anchor_out=anchors,
)
assert slots.tolist() == [9, 10]
assert positions.tolist() == [[1, 2]]
assert anchors.tolist() == [[42, -1, -1]]
```
