# multi_router_topk

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Supported | Supported |
| `auto` | Supported | Supported |
| `torch_native` | Supported | Supported |

## Signature

`auto` selects `triton`.

```python
from sgl_kernel_npu.operators.moe import multi_router_topk


def multi_router_topk(
    logits,
    correction_bias,
    per_expert_scale,
    topk,
    renormalize,
    *,
    num_routers,
    impl="auto",
) -> tuple[torch.Tensor, torch.Tensor]: ...
```

## Description

Fused routing operator for the ERNIE 5.5 Flash Multi-Router Latent MoE. `logits` is the row-major router GEMM output with all routers concatenated, so its shape is `[T, num_routers * E]`, where `T = logits.shape[0]` is the number of tokens, `E = logits.shape[1] / num_routers` is the number of experts per router, `r` in `[0, num_routers)` indexes routers, and `e` in `[0, E)` indexes experts. For each token `t` in `[0, T)`:

1. `scores[t, e] = sum_{r=0}^{num_routers - 1} sigmoid(logits[t, r * E + e])`; sigmoid and accumulation are computed in FP32.
2. `biased_scores[t, e] = scores[t, e] + correction_bias[e]`; the correction bias only steers expert selection and never enters the final weights. `±inf` bias entries are ordered normally: for example, `-inf` masks an expert, and ties among `-inf` entries pick the lowest unused expert ids.
3. `topk_ids[t]` selects the `topk` distinct experts `e` with the largest `biased_scores[t, e]`, in descending order; lower expert ids win ties.
4. `selected[t, k] = scores[t, topk_ids[t, k]]`, gathered from the original scores without the bias, for `k` in `[0, topk)`.
5. If `renormalize=True`, let `denominator[t] = sum_{k=0}^{topk - 1} selected[t, k]`; then `normalized[t, k] = selected[t, k] / denominator[t]` when `denominator[t] != 0`, and `normalized[t, k] = selected[t, k]` otherwise (a zero denominator is replaced by `1.0`). If `renormalize=False`, `normalized[t, k] = selected[t, k]` with no normalization.
6. `topk_weights[t, k] = normalized[t, k] * per_expert_scale[topk_ids[t, k]]`.

Inputs are never modified. NaN inputs are unsupported; `+inf` / `-inf` logits follow IEEE sigmoid semantics. The number of experts per router `E` must not exceed 4096; larger inputs are rejected with `ValueError` before any kernel launch because the triton backend's on-chip expert tiles would exceed the vector-core unified buffer budget.

## Parameters and return value

All tensors must be on the same NPU device. `E` denotes the number of experts per router (`logits.shape[1] / num_routers`).

| Parameter | Type and shape | Default | Description |
| --- | --- | --- | --- |
| `logits` | FP32 or BF16 `[tokens, num_routers * E]` | `Required` | Router GEMM output; inner stride must be 1 and padded row strides are accepted. BF16 is upcast to FP32 before computation. |
| `correction_bias` | contiguous FP32 `[E]` | `Required` | Selection-only bias, one value per expert; `±inf` entries such as `-inf` are ordered normally. |
| `per_expert_scale` | contiguous FP32 `[E]` | `Required` | One scale per expert, multiplied into the weights after optional normalization. |
| `topk` | int | `Required` | Experts per token, `1 <= topk <= E`; the triton backend handles small shapes with a runtime selection loop and large shapes with the hybrid sort path, supporting any value up to `E`. |
| `renormalize` | bool | `Required` | Whether the selected original scores are normalized to sum to 1 per token (a zero denominator falls back to `1.0`); when false, weights are left unnormalized. |
| `num_routers` | int | `Required` | Number of routers folded into the logits width; positive. |
| `impl` | str | `'auto'` | `auto` selects `triton`; `triton` or `torch_native` may be selected explicitly. |

| Return | Type and shape | Description |
| --- | --- | --- |
| `topk_weights` | FP32 `[tokens, topk]` | Selected original scores multiplied by `per_expert_scale[topk_ids]`; normalized to sum to 1 only when `renormalize=True` (a zero denominator falls back to `1.0`). |
| `topk_ids` | INT32 `[tokens, topk]` | Selected expert ids, ordered by descending biased score with lower ids winning ties. |

`tokens == 0` returns empty tensors of the documented shapes. Invalid shapes, dtypes, `topk` or `num_routers` raise `TypeError` / `ValueError` before any kernel launch.

## triton backend

Each program handles a 2D tile of `BLOCK_T` tokens: all expert logits of every router stay on chip while FP32 sigmoids are accumulated in a runtime router loop and the correction bias is added. Batches of at most 16 tokens use `BLOCK_T=1`; larger batches use `BLOCK_T=8`, reduced by the UB tile cap when wide expert or top-k output tiles leave less headroom (a power-of-two row cap derived from two thirds of the vector-core unified buffer for the live `[BLOCK_T, next_power_of_2(experts)]` and `[BLOCK_T, next_power_of_2(topk)]` tiles; at `experts=512, topk=10` the cap keeps `BLOCK_T=8`, while `experts=4096, topk=10` drops to `1`). `experts`, `num_routers`, `topk`, `tokens` and the row stride are runtime scalar kernel arguments; only the padded widths, `BLOCK_T` and the `renormalize` switch are compile-time constants, so different metadata and token counts reuse the same compiled kernel. Top-k uses a runtime repeat-selection loop on the biased score tile only, so code size does not grow with `topk`; the index is recovered with FP32 masked reductions (Ascend integer reductions are much slower), an explicit availability mask prevents re-picking a lane in `-inf` biased-score tiers, and equal scores pick the lower expert id. After selection, the unbiased scores of the selected experts are gathered on chip from the score tile (no per-iteration full-width sum and no global-memory gather); optional normalization, per-expert scaling and stores all happen in the same kernel, and no intermediate `[tokens, experts]` is written to GM. For larger shapes (`tokens >= 64`, `experts >= 64`, and `topk >= 4`), it switches to a three-stage path: a Triton kernel writes FP32 biased scores, `torch.argsort(..., descending=True, stable=True)` orders all experts with exact lower-id tie-breaking, and a Triton finalize kernel reloads contiguous logit and scale rows and gathers the selected unbiased scores and scales on chip via `tl.gather` (no intermediate unbiased-score buffer is allocated).

## torch_native backend

A fully tensorized independent reference: `torch.sigmoid` sum, bias add, `torch.argsort(descending=True, stable=True)` for top-k, gather of the original scores, optional normalization (zero denominator replaced by one) and per-expert scale. The stable sort matches the triton lower-id tie-break.

## Example

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.moe import multi_router_topk

tokens, experts, routers, topk = 16, 512, 2, 10
logits = torch.randn(tokens, routers * experts, device="npu")
correction_bias = torch.randn(experts, device="npu") * 0.02
per_expert_scale = torch.rand(experts, device="npu") + 0.5

weights, ids = multi_router_topk(
    logits,
    correction_bias,
    per_expert_scale,
    topk,
    True,
    num_routers=routers,
)
print(weights.shape, ids.shape, weights.dtype, ids.dtype)
```
