# build_draft_window

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Verified on A3 | Pending device validation |
| `torch_native` | Verified on A3 | Pending device validation |

## Signature

```python
from sgl_kernel_npu.operators.speculative import build_draft_window

def build_draft_window(
    seq_lens, window_size, block_size, *, valid_from=None, impl="auto"
): ...
```

`auto` selects `triton`; it does not silently switch to the reference implementation.

## Description

Build logical KV positions for block-noncausal DSpark draft attention. Every query in a request sees the same trailing prefix and **all** positions of the new block. The operator does not translate positions to physical ring slots, pack target verification inputs, or refresh graph padding.

For committed length `n`, lower bound `v` (default 0), window `W` and block size `D`, let `start = min(n, max(0, n - W, v))`. Write the half-open interval `[start, n + D)` then fill the remaining columns with `-1`. Report length `n - start + D` if `n > 0`, otherwise `0`. A stale bound `v > n` removes the prefix only. For `n = 0` the block positions are still written; consumers must use the length.

## Arguments and returns

All tensors are on the same device. The caller supplies nonnegative logical positions that fit in int32, including the last draft position. No input is modified. `B` is the number of requests and `K = 128 * ceil((W + D) / 128)`.

| Argument | Type | Meaning and constraints |
| --- | --- | --- |
| `seq_lens` | Tensor | Contiguous int32 or int64 `[B]` committed lengths. `B = 0` is allowed. |
| `window_size` | int | `W >= 0`, maximum visible prefix length. |
| `block_size` | int | `D >= 1`; `W + D <= 512`. |
| `valid_from` | Tensor or None | Optional contiguous int32 or int64 `[B]` earliest readable position, already gathered in request order. Default `None`. |
| `impl` | str | `auto` (default), `triton`, or `torch_native`. |

| Return | Type | Meaning |
| --- | --- | --- |
| `positions` | Tensor | Contiguous int32 `[B * D, K]`, request-major, `D` identical rows per request. |
| `lengths` | Tensor | Contiguous int32 `[B * D]`, one valid length per query row. |

## triton

One NPU launch computes the visible range and both outputs. The grid is capped by the device vector core count. An empty batch needs no launch. The position tensor must fit in `2**31 - 1` elements.

## torch_native

The PyTorch reference computes a start position per request, masks padded columns and repeats rows for the draft queries.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.speculative import build_draft_window

prefix = torch.tensor([9, 7, 0], dtype=torch.int32, device="npu")
lower = torch.tensor([6, 11, 0], dtype=torch.int64, device="npu")
positions, lengths = build_draft_window(prefix, 4, 2, valid_from=lower)
reference = build_draft_window(prefix, 4, 2, valid_from=lower, impl="torch_native")
torch.testing.assert_close((positions, lengths), reference, rtol=0, atol=0)
assert lengths.cpu().tolist() == [5, 5, 2, 2, 0, 0]
```
