# bf16_mega_gate

## Hardware support

| impl | arch22 | arch35 |
| --- | --- | --- |
| `auto` | Unsupported | Supported |
| `deep_gemm` | Unsupported | Supported |
| `torch_native` | Unsupported | Supported |

## Signature

```python
from sgl_kernel_npu.operators.moe import bf16_mega_gate

bf16_mega_gate(x, weight, topk, *, bias=None, routed_scaling_factor=1.0, mask=None,
    image_bias=None, image_token_mask=None, fix_routing_mask=None,
    unmapped_topk_idx=None, to_physical_map=None, logical_count=None, ep_rank=0,
    out=None, impl='auto')
```

On arch35, `auto` selects `deep_gemm` and loads the separately installed DeepGEMM-Ascend package on first use.

## Description

Compute `s = sqrt(softplus(x @ weight.T))`. Select K experts by `s + bias`, substituting `image_bias` on image rows. Fixed routes read logical IDs directly. For selected scores `v`, return `v / (sum(v) + 1e-20) * routed_scaling_factor`. Invalid rows override all modes and return IDs of -1 and zero weights.

## Parameters and return value

Use contiguous tensors on one NPU. T is the token count, H the hidden width, E the expert count and R the maximum replica count.

| Parameter | Default | Type, shape and constraints |
| --- | --- | --- |
| `x` | Required | BF16 NPU tensor `[T,H]`. T ≤ 2²⁰ and H is a positive multiple of 128. |
| `weight` | Required | BF16 router matrix `[E,H]`. E is a multiple of 4 from 4 to 512. |
| `topk` | Required | Integer K in `[1, min(E, 32)]`. |
| `bias` | `None` | FP32 tensor `[E]` for selection only. |
| `routed_scaling_factor` | `1.0` | Finite float applied after normalization. |
| `mask` | `None` | Boolean tensor `[T]`. True marks a valid token. |
| `image_bias` | `None` | FP32 tensor `[E]` replacing `bias` on image rows. |
| `image_token_mask` | `None` | Boolean tensor `[T]`. Supply together with `image_bias`. |
| `fix_routing_mask` | `None` | Boolean tensor `[T]`. True selects fixed IDs from `unmapped_topk_idx`. |
| `unmapped_topk_idx` | `None` | Int64 tensor `[T,K]`. Required for fixed routing. Receives logical IDs for all rows before remapping. |
| `to_physical_map` | `None` | Int32 tensor `[E,R]` mapping logical experts to physical replicas. |
| `logical_count` | `None` | Int32 tensor `[E]` of replica counts in `[1,R]`. Supply together with `to_physical_map`. |
| `ep_rank` | `0` | Nonnegative integer expert-parallel rank for replica selection. |
| `out` | `None` | Pair of preallocated tensors matching the return values. The ID buffer must not overlap `unmapped_topk_idx`. |
| `impl` | `"auto"` | String selecting `auto`, `deep_gemm` or `torch_native`. |

Returns `(ids, weights)` in this order. When supplied, `out` holds both results.

| Return value | Type | Shape | Dtype | Description |
| --- | --- | --- | --- | --- |
| `ids` | `torch.Tensor` | `[T,K]` | `torch.int64` | Logical expert IDs, or physical IDs when remapping is enabled. Invalid rows contain -1. |
| `weights` | `torch.Tensor` | `[T,K]` | `torch.float32` | Normalized and scaled route weights. Invalid rows contain zeros. |

## deep_gemm

Calls `bf16_mega_gate` with shared experts excluded. Ties at the selection boundary are unspecified. Supply valid IDs on fixed rows. Keep the logical ID buffer separate from the ID output so both results survive remapping.

## torch_native

The PyTorch reference uses `(row * 23333 + ep_rank) % count` to choose a replica. The multiplier matches DeepGEMM-Ascend’s `mega_gate.hpp` so both implementations select the same physical expert.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.moe import bf16_mega_gate

x = torch.ones((1, 5120), device="npu", dtype=torch.bfloat16)
w = torch.randn((384, 5120), device="npu", dtype=x.dtype)
ids, weights = bf16_mega_gate(x, w, 6, impl="auto")
```
