# split_qk_gemma_rmsnorm_rope_pos_cache

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Unsupported | Supported |
| `torch_native` | Unsupported | Unverified |

## Signature

```python
from sgl_kernel_npu.operators.norm import split_qk_gemma_rmsnorm_rope_pos_cache

def split_qk_gemma_rmsnorm_rope_pos_cache(
    input_tensor,
    positions,
    cos_sin_cache,
    q_weight,
    k_weight,
    eps,
    *,
    impl="auto",
):
    ...
```

`auto` selects the lazily imported `triton` implementation. The operator is
registered only for arch35 and does not silently fall back to another backend.

## Description

This operator targets the MiniMax M3.1 MSA index projection on TP8. It splits a
packed Q/K projection, applies per-head Gemma RMSNorm, then applies 64-dimensional
NeoX rotary embedding from position-indexed cache rows. One CANN RMSNorm call
produces Q and both reciprocal RMS values; the Triton kernel reuses the K
reciprocal RMS, applies the independent K weight, rotates both heads, and writes
the two outputs.

The input contains one 128-dimensional Q followed by one 128-dimensional K per
row. `q_weight` and `k_weight` are direct Gemma multipliers (for example,
SGLang's `gemma_weight`); this operator does not add one. The cache layout is
`[cos32 | sin32]`. Positions are converted to int32 and clamped on-device to
`[0, max_seq - 1]`, preserving graph capture.

For each head $x \in \{q,k\}$ and its direct multiplier $w_x$, normalization is

$$
n_x=\operatorname{BF16}\left(x\,\operatorname{rsqrt}
\left(\operatorname{mean}(x^2)+\epsilon\right)w_x\right).
$$

Writing the first 64 features as $(a,b)$ with 32 features in each half, the
rotated prefix is

$$
\operatorname{RoPE}(n_x)_{0:64}=\operatorname{BF16}
\left(a\cos-b\sin,\ b\cos+a\sin\right),
$$

and features 64 through 127 retain their normalized BF16 values.

## Parameters and return value

| Parameter | Type | Shape | Dtype | Default | Description and constraints |
| --- | --- | --- | --- | --- | --- |
| `input_tensor` | Tensor | `[N, 256]` | BF16 | required | Contiguous NPU tensor containing packed Q/K; N must be positive and even. |
| `positions` | Tensor | `[N]` | int32/int64 | required | Contiguous cache row indices on the same NPU. |
| `cos_sin_cache` | Tensor | `[max_seq, 64]` | BF16 | required | Non-empty contiguous packed cosine/sine cache on the same NPU. |
| `q_weight` | Tensor | `[128]` | BF16 | required | Contiguous direct Q Gemma multiplier on the same NPU. |
| `k_weight` | Tensor | `[128]` | BF16 | required | Contiguous direct K Gemma multiplier on the same NPU. |
| `eps` | int/float | scalar | — | required | Finite positive Python RMSNorm epsilon; bool is rejected. |
| `impl` | str | — | — | `"auto"` | Keyword-only: `auto`, `triton`, or `torch_native`. |

The return value is `(q, k)`. Both outputs are new contiguous BF16 tensors of
shape `[N, 128]` on the input device. Inputs are not modified.

| Return value | Type | Shape | Dtype | Description |
| --- | --- | --- | --- | --- |
| `q` | Tensor | `[N, 128]` | BF16 | New contiguous normalized and rotated Q on the input NPU. |
| `k` | Tensor | `[N, 128]` | BF16 | New contiguous normalized and rotated K on the input NPU. |

## triton backend

The Triton backend preserves the production CANN RMSNorm reduction and BF16
rounding boundary. It processes two rows per Triton tile, the layout validated
for the M3.1 target-verify graph shapes 8, 64, 256, and 512.

## torch_native backend

The independent `torch_native` backend computes RMSNorm in FP32, explicitly
rounds normalized heads to BF16 before RoPE, and performs rotation in FP32
before the BF16 output cast. Reduction and reciprocal-square-root differences
may prevent bitwise equality, so accuracy tests use the repository BF16
tolerance.

## Example

```python
import torch

from sgl_kernel_npu.operators.norm import split_qk_gemma_rmsnorm_rope_pos_cache

rows = 8
packed_qk = torch.randn(rows, 256, device="npu", dtype=torch.bfloat16)
positions = torch.arange(rows, device="npu", dtype=torch.int64)
angles = torch.zeros(128, 32, device="npu", dtype=torch.bfloat16)
cos_sin_cache = torch.cat((angles.cos(), angles.sin()), dim=-1)
q_weight = torch.ones(128, device="npu", dtype=torch.bfloat16)
k_weight = torch.ones_like(q_weight)
q, k = split_qk_gemma_rmsnorm_rope_pos_cache(
    packed_qk,
    positions,
    cos_sin_cache,
    q_weight,
    k_weight,
    1e-6,
)
q_ref, k_ref = split_qk_gemma_rmsnorm_rope_pos_cache(
    packed_qk,
    positions,
    cos_sin_cache,
    q_weight,
    k_weight,
    1e-6,
    impl="torch_native",
)
```
