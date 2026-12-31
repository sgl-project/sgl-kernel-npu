# bf16_mega_gate

## Hardware support

| impl | arch22 | arch35 |
| --- | --- | --- |
| `auto` | Unsupported | `deep_gemm` |
| `deep_gemm` | Unsupported | Supported |
| `torch_native` | Unsupported | Supported |

## Function signatures

```python
from sgl_kernel_npu.operators.moe import bf16_mega_gate

bf16_mega_gate(x, weight, topk, *, bias=None, routed_scaling_factor=1.0, mask=None,
    image_bias=None, image_token_mask=None, fix_routing_mask=None,
    unmapped_topk_idx=None, to_physical_map=None, logical_count=None, ep_rank=0,
    out=None, impl='auto')
```

`auto` loads the separately installed DeepGEMM-Ascend package on first use.

## Semantics

Compute `s = sqrt(softplus(x @ weight.T))`. Select K experts by `s + bias`, substituting `image_bias` on image rows. Fixed routes read logical IDs directly. For selected scores `v`, return `v / (sum(v) + 1e-20) * routed_scaling_factor`. Invalid rows override all modes and return IDs of -1 and zero weights.

## Parameters and returns

Use contiguous tensors on one NPU. T counts rows, H is the hidden width, E counts experts and R is the replica limit.

| Parameter | Type, shape and constraints |
| --- | --- |
| `x`, `weight` | BF16 `[T,H]`, `[E,H]`. H is a positive multiple of 128, E a positive multiple of 4 up to 512 and 0 ≤ T ≤ 2²⁰ |
| `topk` | Integer K in [1, min(E, 32)] |
| `bias`, `routed_scaling_factor` | Optional FP32 `[E]`, default no bias. Finite float scale, default 1 |
| `mask` | Optional bool `[T]`, true for valid rows |
| `image_bias`, `image_token_mask` | Optional pair of FP32 `[E]` and bool `[T]` |
| `fix_routing_mask`, `unmapped_topk_idx` | Optional bool `[T]`. Fixed rows read logical IDs from int64 `[T,K]`. When provided, this buffer receives logical IDs for all rows before remapping |
| `to_physical_map`, `logical_count`, `ep_rank` | Optional int32 pair `[E,R]`, `[E]` with counts in [1,R]. Nonnegative EP rank, default 0 |
| `out` and result | Optional output pair. Returns int64 IDs then FP32 weights, both `[T,K]`. Writes directly into `out` when given |
| `impl` | String, default `auto` |

## deep_gemm

Calls `bf16_mega_gate` with shared experts excluded. Ties at the selection boundary are unspecified. Supply valid IDs on fixed rows. Keep the logical ID buffer separate from the ID output so both results survive remapping.

## torch_native

Computes an independent PyTorch reference. The replica is `(row * 23333 + ep_rank) % count` for each logical expert.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.moe import bf16_mega_gate

x = torch.ones((1, 5120), device="npu", dtype=torch.bfloat16)
w = torch.randn((384, 5120), device="npu", dtype=x.dtype)
ids, weights = bf16_mega_gate(x, w, 6, impl="auto")
```
