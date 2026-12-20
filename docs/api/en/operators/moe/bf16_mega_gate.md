# bf16_mega_gate

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `deep_gemm` | Unsupported | Supported |
| `torch_native` | Unsupported | Supported |

## Signature

```python
from sgl_kernel_npu.operators.moe import bf16_mega_gate

def bf16_mega_gate(x, weight, topk, bias=None, routed_scaling_factor=1.0, *, impl="auto"): ...
```

`auto` selects `deep_gemm` on arch35.

## Description

Fuse the router projection with expert selection. Let `s = sqrt(softplus(x @ weight.T))`. Select the top k entries of `s + bias` per row. For the selected IDs, return `s_i * routed_scaling_factor / (sum(selected s) + 1e-20)`. Apply the routing scale once. Shared experts are handled separately.

## Parameters

Pass contiguous tensors on the same NPU.

| Name | Type | Description |
| --- | --- | --- |
| `x` | BF16 Tensor | `[T,H]`, T ≤ 2²⁰, H a positive multiple of 128. |
| `weight` | BF16 Tensor | `[E,H]`, E a multiple of 4 in 4–512. |
| `topk` | int | 1 to `min(E,32)`. |
| `bias` | FP32 Tensor / None | `[E]`, used only for ranking. Default `None`. |
| `routed_scaling_factor` | float | Finite multiplier, default `1.0`. |
| `impl` | str | `"auto"` (default), `"deep_gemm"` or `"torch_native"`. |

## Returns

| Name | Description |
| --- | --- |
| `output` | `(ids, weights)` with int64 logical expert IDs and FP32 weights, both `[T,topk]`. Pair by position. Order and tie breaking are unspecified. |

## deep_gemm

Build and install [sgl-deepgemm-ascend](../../../../../python/deep_gemm/operators.md) from this repository. The backend loads it on first use and calls `bf16_mega_gate`.

## torch_native

The reference computes on CPU and returns the result on the input NPU. Select it explicitly for correctness checks.

## Example

```python
import torch
from sgl_kernel_npu.operators.moe import bf16_mega_gate

x = torch.randn(288, 5120, device="npu", dtype=torch.bfloat16)
w = torch.randn(384, 5120, device="npu", dtype=torch.bfloat16)
ids, weights = bf16_mega_gate(x, w, 6, routed_scaling_factor=1.5, impl="auto")
assert ids.shape == weights.shape == (288, 6)
```
