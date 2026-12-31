# radix_topk

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `deepselect` | Unsupported | Supported |
| `torch_native` | Unsupported | Supported |

## Signature

```python
from sgl_kernel_npu.operators.sample import radix_topk

def radix_topk(
    scores: torch.Tensor,
    k: int,
    *,
    sorted: bool = True,
    impl: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor]:
    ...
```

## Description

Select the `k` largest values and their `int64` column indices from each row of `scores` (sorted descending when `sorted=True`).

On NPU `arch35`, `impl="auto"` lazily loads the separately installed `deep_select` package (`>= 1.1.0`, excluding pre-release/dev builds) and accelerates compatible 2D FP32 score matrices (such as large-vocabulary greedy speculative logprobs) via radix top-k selection, automatically falling back to `torch_native` (`torch.topk`) when `deep_select` is unavailable or input constraints are not met.

Tie-breaking order under `deepselect` may differ from `torch.topk` while returning bit-exact values. On rows containing `NaN` (for example after `log_softmax` on a row with `+inf` or all `-inf`), `deepselect` runs with `abort_when_nan_found=False` and clamps output indices in place into `[0, V - 1]` with zero host synchronization.

## Parameters and return value

| Parameter | Type | Shape | Dtype | Default | Description and constraints |
| --- | --- | --- | --- | --- | --- |
| `scores` | `torch.Tensor` | `[R, V]` (for `deepselect`) | `float32` (for `deepselect`) | Required | Row-wise score matrix on NPU. For `deepselect`: non-empty 2D `float32`, `V < 2**21`, `V * 4 % input_alignment == 0`. Non-contiguous or unaligned inputs are materialized via `.contiguous()`. |
| `k` | `int` | — | — | Required | Number of top entries to select. Must be `>= 0`; for `deepselect`, `0 < k <= min(4096, V)`. |
| `sorted` | `bool` | — | — | `True` | Keyword-only. Whether returned per-row values are sorted in descending order. |
| `impl` | `str` | — | — | `"auto"` | Keyword-only. `"auto"` uses `"deepselect"` on `arch35` with automatic fallback to `"torch_native"`; `"deepselect"` strictly enforces all DeepSelect requirements; `"torch_native"` calls `torch.topk`. |

| Return value | Type | Shape | Dtype | Description and constraints |
| --- | --- | --- | --- | --- |
| `values` | `torch.Tensor` | `[..., k]` | Same as `scores` | Selected top-k values per row. |
| `indices` | `torch.Tensor` | `[..., k]` | `int64` | Corresponding column indices in `[0, V - 1]`. |

## deepselect backend

Lazily imports `deep_select` (`>= 1.1.0`, stable release) on first invocation without adding a hard install-time dependency. Invokes `deep_select.topk(..., sorted=sorted, indices_type=torch.int64, abort_when_nan_found=False)` followed by in-place `indices.clamp_(max=vocab_size - 1)`.

## torch_native backend

Calls `torch.topk(scores, k, dim=-1, sorted=sorted)`.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.sample import radix_topk

scores = torch.randn(32, 129280, device="npu", dtype=torch.float32)
values, indices = radix_topk(scores, 5, sorted=True, impl="auto")
assert values.shape == (32, 5)
assert indices.dtype == torch.int64
```
