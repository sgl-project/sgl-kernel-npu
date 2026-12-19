# mhc_combine_norm

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Supported | Not verified |
| `torch_native` | Supported | Not verified |

## Signature

```python
from sgl_kernel_npu.operators.hyper_conn import mhc_combine_norm

mhc_combine_norm(residual, pre, norm_weight, eps, *, layer_output=None, post=None, comb=None, impl="auto")
```

## Description

Fold four residual streams with the **supplied** `pre` coefficients and apply RMSNorm once. Optionally update each destination stream first: `updated[i] = post[i] * layer_output + sum(comb[j, i] * residual[j] for j in range(4))`. Round the update and then the weighted fold to BF16 before normalizing in FP32. The caller remains responsible for computing the next coefficients and managing any stream dependencies. This is not a replacement for `mhc_pre_dpskv4`.

## Parameters and return values

Use contiguous tensors on one NPU. Supply the last three tensors together or omit all three.

| Parameter | Type and shape | Meaning |
| --- | --- | --- |
| `residual` | BF16 `[tokens, 4, 5120]` | Input streams. |
| `pre` | FP32 `[tokens, 4]` | Coefficients for the current fold. |
| `norm_weight` | BF16 `[5120]` | RMSNorm gain. |
| `eps` | float | Positive finite RMSNorm epsilon. |
| `layer_output` | BF16 `[tokens, 5120]` | Optional layer output. |
| `post` | FP32 `[tokens, 4]` | Optional layer-output coefficients. |
| `comb` | FP32 `[tokens, 4, 4]` | Optional mixing matrix indexed by source, then destination. |
| `impl` | str | `auto` selects `triton`; `torch_native` selects the reference. |

Returns `(updated, normalized)` in BF16 with shapes `[tokens, 4, 5120]` and `[tokens, 5120]`. Inputs are not modified. Without a post-mix, `updated` shares storage with `residual`.

## triton backend

Each program handles a sequence of token rows. It reduces the squared values of a 4096-element tile and a 1024-element tile without materializing the folded tensor in global memory.

## torch_native backend

Performs the optional post-mix, fold and RMSNorm separately. Reduction order can cause small rounding differences.

## Example

```python
import torch
from sgl_kernel_npu.operators.hyper_conn import mhc_combine_norm

residual = torch.randn(8, 4, 5120, device="npu", dtype=torch.bfloat16)
pre = torch.full((8, 4), 0.25, device=residual.device, dtype=torch.float32)
gain = residual.new_ones(5120)
updated, normalized = mhc_combine_norm(residual, pre, gain, 1e-6)
assert normalized.shape == (8, 5120)
```
