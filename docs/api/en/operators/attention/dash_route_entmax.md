# dash_route_entmax

## Hardware support

| Implementation | arch22 (2201) | arch35 (3510) |
| --- | --- | --- |
| `triton` | Supported | Supported |
| `torch_native` | Supported | Supported |

`auto` uses `triton` for the window-free, non-relative route when the shape
constraints hold and otherwise uses `torch_native`. Requesting `impl="triton"`
raises for an unsupported shape rather than switching backends.

## Signature

```python
from sgl_kernel_npu.operators.attention import dash_route_entmax

def dash_route_entmax(
    *,
    rows,
    scores,
    img,
    has_img,
    base,
    out_idx,
    out_bias,
    W,
    idx_scale,
    prior_floor,
    sigma,
    budget,
    M,
    block_w,
    has_win,
    rel,
    impl="auto",
):
    ...
```

`auto` prefers `triton`, with `torch_native` as the fallback for unsupported
shapes or the windowed/relative modes.

## Description

DASH router tail over `W` candidate block columns. For each of `rows` query
rows, the operator marks candidate blocks from the scores (and optional image
mask), selects the top-`M` candidates by scaled score, solves the 1.5-entmax
prior over those `M` values, keeps at most `budget` candidates, and writes the
selected logical block IDs and centered log-prior biases:

```text
y     = (x_topM - max(x_topM)) * 0.5    # x_topM: top-M candidate scores multiplied by idx_scale
prior = clamp(y - tau, 0) ** 2             # tau solves sum(prior over candidates) = 1
bias  = (log(max(prior, prior_floor)) - mean_kept(log(max(prior, prior_floor)))) / sigma
```

Here `mean_kept` averages only over the slots retained by the candidate and
`budget` filters (`prior` is 0 outside the entmax support and clamped by
`prior_floor` inside the log). The selected blocks are packed into the front of
`out_idx` / `out_bias`; unused slots and any columns from `M` to the output
buffer width are padded with `-1` and `0`. When `has_img` is true and the image mask
leaves no candidate for a row, that row falls back to all remote candidates.
This top-`M` selection before entmax matches the official HF inference router
(`modeling_deepseekv2.py`, `_infer_route_select` / `configure_dash_inference`,
default `DASH_INFER_TOPM=16`) and vLLM's `DashRouterMath.route_and_select`. The
training forward (`dash_attention.py`, `DashAttention`) instead solves 1.5-entmax
over all candidate blocks before the hard top-k budget, so the entmax
threshold and log-prior bias can differ when the support is wider than `M`.
The Triton backend supports only `has_win == False` and `rel == False`. With
`n = min(block_w, scores.shape[1])`, it requires `n <= W`, `1 <= M <= n` with
a power-of-two `M` no larger than 64, `next_power_of_2(n) <= 4096`, unit
last-dimension strides on `scores`, `out_idx`, `out_bias` (and `img` when
`has_img`), and output buffers with shape `[>=rows, >=M]`. Inputs outside these
constraints fall back to `torch_native` for `impl="auto"` and raise for explicit
`impl="triton"`.

## Parameters and return values

| Parameter | Type / shape | Description |
| --- | --- | --- |
| `rows` | int | Number of query rows to process. |
| `scores` | Tensor `[>=rows, width]`; FP32 | Candidate block scores. |
| `img` | Tensor `[>=rows, width]`; bool/INT8 or None | Image candidate mask; required when `has_img` is true. |
| `has_img` | bool | Whether the image mask is applied. |
| `base` | Tensor `[>=rows]`; INT32/INT64 | Base column per row for windowed mode; unused when `has_win` is false. |
| `out_idx` | Tensor `[>=rows, >=M]`; INT32 | Destination for selected block indices, written in place; unused slots and columns `>= M` are set to `-1`. |
| `out_bias` | Tensor `[>=rows, >=M]`; FP32 | Destination for biases, written in place; unused slots and columns `>= M` are set to `0`. |
| `W` | int | Logical block width. |
| `idx_scale` | float | Score scale applied to candidate scores before selection and entmax. |
| `prior_floor` | float | Lower bound for the entmax prior inside the log. |
| `sigma` | float | Positive denominator of the centered log-prior bias. |
| `budget` | int | Hard top-k budget applied to the top-M candidates, clamped by `M` and the row width. |
| `M` | int | Number of top-M entmax candidates and output slots (integer `>= 1`); Triton requires a power of two no larger than 64 and `1 <= M <= min(block_w, scores.shape[1])`. |
| `block_w` | int | Row width used by Triton, usually `next_power_of_2(W)`. |
| `has_win` | bool | Windowed score mode; `torch_native` only. |
| `rel` | bool | Relative score columns; `torch_native` only. |
| `impl` | str, keyword-only, default `"auto"` | `auto`, `triton` or `torch_native`. |

The operator returns `None` and writes `out_idx` and `out_bias`.

## triton backend

The Ascend Triton kernel selects top-M candidate scores with bounded argmax
passes (placing selected columns and non-candidates below each remaining
candidate) and solves 1.5-entmax over the candidate values in registers. It
writes the first `M` columns and pads remaining columns up to the `out_idx` /
`out_bias` buffer width with `-1` / `0`; unsupported inputs return before
launching, so no partial output is produced for an unsupported request. The
launch keeps `ROWS * BLOCK <= 4096` within the UB budget measured on A3/CANN
9.2.0 with `M=16` and rejects `next_power_of_2(n)` above 4096 before compiling.

## torch_native backend

An independent torch implementation handles the full-width, windowed and
relative score modes with the same top-M selection order, ranks candidates by
scaled score with non-candidates below every candidate, deduplicates padded
top-k indices, and packs kept candidates into the front with `-1` / `0` padding
in all remaining slots and columns up to the buffer width. It is the accuracy
reference.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.attention import dash_route_entmax

rows, W, M = 2, 8, 4
scores = torch.randn(rows, W, device="npu", dtype=torch.float32)
out_idx = torch.empty(rows, M, device="npu", dtype=torch.int32)
out_bias = torch.empty(rows, M, device="npu", dtype=torch.float32)
dash_route_entmax(
    rows=rows,
    scores=scores,
    img=None,
    has_img=False,
    base=torch.zeros(rows, dtype=torch.int32, device="npu"),
    out_idx=out_idx,
    out_bias=out_bias,
    W=W,
    idx_scale=1.0,
    prior_floor=1e-4,
    sigma=1.0,
    budget=3,
    M=M,
    block_w=W,
    has_win=False,
    rel=False,
)
```
