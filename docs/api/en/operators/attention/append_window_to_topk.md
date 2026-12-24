# append_window_to_topk

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Supported | Supported |
| `torch_native` | Supported | Supported |

## Signature

`auto` is registered to the same entry point as `triton`. All tensors must be on
the same NPU device. In paged mode with live queries (`M > 0`), `page_table`
must have at least one page column (`N_pages >= 1`).

```python
from sgl_kernel_npu.operators.attention import append_window_to_topk

def append_window_to_topk(
    topk_slots,
    seq_lens,
    page_table,
    *,
    window,
    page_size,
    alignment,
    page_rows=None,
    ragged_offsets=None,
    impl="auto",
): ...
```

## Description

Merge the historical TopK indices selected by the DSA indexer with the trailing `window` sliding-window tokens into one fixed-width index matrix, so a downstream Sparse MLA consumes both parts in a single softmax.

For live query row `row < M` with `M = seq_lens.numel()`:

```text
L          = max(seq_lens[row], 0)
topk_len   = min(max(L - window, 0), K)
window_len = min(L, window)
out_length = topk_len + window_len
```

- `output[row, :topk_len]` copies `topk_slots[row, :topk_len]` unchanged. The historical top-k is already address-translated, so this operator applies no page-table mapping and no reordering to it.
- The window covers logical positions `L - window_len ... L - 1`:
  - Ragged mode: `slot = ragged_offsets[row] + position`; `ragged_offsets` wins over the paged arguments.
  - Paged mode: `page_row = page_rows[row]` (or `row` when omitted), `slot = page_table[page_row, position // page_size] * page_size + position % page_size`.
- Window slots start directly after the valid top-k, not at a fixed column `K`.
- Columns from `out_length` to `out_width - 1` are `-1`.
- Graph-padding rows `row >= M` are fully `-1` with `lengths[row] = 0`.
- `lengths[row] = topk_len + window_len`.

The output width is fixed:

```text
out_width = ceil((K + window) / alignment) * alignment
```

For the ERNIE 5.5 Flash main path `K=2048`, `window=128`, `alignment=128`, this is `out_width=2176` regardless of the sequence length, which supports graph capture and replay with a stable shape. Every call rewrites the entire output, including padding rows, so a replay never leaks a previous call's indices.

Example: `K=2048`, `window=128`, `L=200` gives `topk_len=72`, `window_len=128`, so the row is `[72 prefix indices | 128 window indices | 1976 x -1]` with `lengths=200`.

Boundary behavior:

- `T=0` returns empty `(0, out_width)` and `(0,)` tensors without launching the kernel.
- `M=0` with `T>0` makes every row a padding row; no input metadata is read, so an empty `page_table` is accepted.
- Paged mode with `M > 0` requires `N_pages >= 1`; without `page_rows`, `page_table` needs at least `M` rows (`B >= M`), and with `page_rows` it needs at least one row. Invalid metadata raises `ValueError`/`TypeError` before dispatch.
- No input tensor is modified.
- Ragged mode still requires the `page_table` argument, but neither its contents nor `page_rows` are read.

## Parameters and return value

Arguments are validated on the host from metadata only (no device-value reads) before implementation dispatch; invalid types, shapes, strides or devices raise `TypeError` or `ValueError`.

| Parameter | Type | Shape | Dtype | Default | Description and constraints |
| --- | --- | --- | --- | --- | --- |
| `topk_slots` | `torch.Tensor` | `[T, K]` | `torch.int32` | Required | Historical TopK physical KV slots on an NPU device; `T >= 0`, `K >= 0`, values already address-translated. Inner stride must be 1; non-tight row strides are supported. Not modified. |
| `seq_lens` | `torch.Tensor` | `[M]` | `torch.int32` | Required | 1D contiguous tensor on the same NPU device; `0 <= M <= T`. Visible length per live query; negative values are treated as 0. Rows `M..T-1` are graph-padding rows. Not modified. |
| `page_table` | `torch.Tensor` | `[B, N_pages]` | `torch.int32` | Required | 2D tensor on the same NPU device with inner stride 1; non-tight row strides are supported. In paged mode with `M > 0`: `N_pages >= 1`; when `page_rows is None`, `B >= M`; when `page_rows` is provided, `B >= 1`; referenced entries must map to readable physical pages. Ignored in ragged mode. Not modified. |
| `window` | `int` | — | — | Required | Keyword-only positive integer sliding-window size; `bool` is rejected. |
| `page_size` | `int` | — | — | Required | Keyword-only positive integer KV page size. Power-of-two sizes use shift/mask lookup; other sizes use floor division and remainder. |
| `alignment` | `int` | — | — | Required | Keyword-only positive integer output-width alignment; `out_width = ceil((K + window) / alignment) * alignment`. |
| `page_rows` | `torch.Tensor` or `None` | `[P]` with `P >= M` | `torch.int32` | `None` | Keyword-only optional contiguous 1D tensor on the same NPU device; maps query row `row` to `page_table[page_rows[row]]`. `None` means `page_row = row`. Ignored when `ragged_offsets` is given. Not modified. |
| `ragged_offsets` | `torch.Tensor` or `None` | `[P]` with `P >= M` | `torch.int32` | `None` | Keyword-only optional contiguous 1D tensor on the same NPU device; gives each query's start offset in the flattened KV. When present it takes priority over `page_rows` and `page_table`. Not modified. |
| `impl` | `str` | — | — | `"auto"` | Keyword-only; accepts `"auto"`, `"triton"`, or `"torch_native"`. `auto` selects the Triton implementation. |

| Return value | Type | Shape | Dtype | Description and constraints |
| --- | --- | --- | --- | --- |
| `slots` | `torch.Tensor` | `[T, out_width]` | `torch.int32` | Newly allocated tensor on the same NPU device as `topk_slots`. Live rows contain `[valid top-k \| window slots \| -1 padding]`; padding rows are all `-1`. The entire buffer is rewritten on every call. `T=0` returns an empty `[0, out_width]` tensor. |
| `lengths` | `torch.Tensor` | `[T]` | `torch.int32` | Newly allocated tensor on the same NPU device. Holds the valid index count `topk_len + window_len` per row, and 0 for padding rows. `T=0` returns an empty `[0]` tensor. |

Side effects: no input tensor is modified; `slots` and `lengths` are newly allocated and fully rewritten on every call, so graph replay never retains indices from an earlier call.

The first release takes legal page tables and ragged metadata as its input contract: live queries must map to readable physical pages, and the translated slots must stay within int32 range. Metadata inputs must be `torch.int32`.

## triton backend

A fused Triton-Ascend kernel where each program handles one complete query row in three phases: an unmasked vector store fills full fixed-width `-1` tiles (tail tile masked to `out_width`); a masked store then copies the historical top-k within the valid length, with the prefix load masked by `live` so graph-padding rows never read `topk_slots`; and finally the window positions, page-table gather (or ragged offset add) and masked store run on `WINDOW_BLOCK` lanes. All three phases are tiled in chunks of at most 2048 lanes (`FILL_BLOCK`, `PREFIX_BLOCK`, and `WINDOW_BLOCK`; `PREFIX_BLOCK` tiles the prefix copy as well), so large `K`, `window` or `alignment` values keep each phase's live vectors within the unified-buffer budget. Length computation, index merge and padding all happen in the same kernel, and every output row is fully overwritten. It reads only kernel arguments and input metadata: no host-device synchronization, no `item()`, and no output shape derived from device data, so graph capture and replay are supported.

`page_size` is a compile-time constant; when it is a power of two, shifts and masks replace division and modulo, which is the main-path `page_size=64` case; non-power-of-two values use integer floor division and remainder. Ragged and paged lookup are selected by the `RAGGED` constant branch, so there is no runtime branch overhead.

## torch_native backend

An independent, fully tensorized PyTorch reference. It has no Python row loop and no `item()`, and doubles as a tensorized performance baseline.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.attention import append_window_to_topk

device = "npu"
T, K, M = 8, 2048, 6
topk_slots = torch.randint(0, 1 << 20, (T, K), dtype=torch.int32, device=device)
seq_lens = torch.tensor([0, 1, 128, 200, 2176, 4096], dtype=torch.int32, device=device)
page_table = torch.arange(64 * 64, dtype=torch.int32, device=device).reshape(64, 64)

slots, lengths = append_window_to_topk(
    topk_slots,
    seq_lens,
    page_table,
    window=128,
    page_size=64,
    alignment=128,
    impl="auto",
)
print(slots.shape, lengths.tolist())  # torch.Size([8, 2176]) [0, 1, 128, 200, 2176, 2176, 0, 0]
```
