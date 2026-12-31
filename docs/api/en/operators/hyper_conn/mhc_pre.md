# mhc_pre

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` / `auto` | Supported | Supported |
| `torch_native` | Supported | Supported |

`auto` selects `triton` with no fallback. All tensor arguments must be on the same NPU device.

## Signature

```python
from sgl_kernel_npu.operators.hyper_conn import mhc_pre

def mhc_pre(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    *,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float | None = None,
    eps_outside_sqrt: bool = False,
    impl: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...
```

## Description

Implements SGLang's `mhc_pre` semantics for ERNIE 5.5 Flash and DeepSeek V4-style mHC pre-mixing, including an optional fused input RMSNorm. With `T` tokens, `n = hc_mult` streams, hidden size `D`, `K = n * D`, and `M = n * (2 + n)`:

```text
flat     = residual.reshape(T, K).float()
mean_sq  = mean(flat * flat, dim=-1)
rms      = 1 / (sqrt(mean_sq) + rms_eps)     # eps_outside_sqrt=True
rms      = rsqrt(mean_sq + rms_eps)          # eps_outside_sqrt=False
mixes    = (flat @ fn.T) * rms               # FP32 [T, M]
pre      = sigmoid(mixes[:, :n] * hc_scale[0] + hc_base[:n]) + hc_pre_eps
post     = hc_post_mult_value * sigmoid(mixes[:, n:2n] * hc_scale[1] + hc_base[n:2n])
comb     = mixes[:, 2n:].view(T, n, n) * hc_scale[2] + hc_base[2n:].view(n, n)
comb     = comb.softmax(-1) + hc_sinkhorn_eps
comb     = comb / (comb.sum(-2, keepdim=True) + hc_sinkhorn_eps)
for sinkhorn_repeat - 1 rounds:
    comb = comb / (comb.sum(-1, keepdim=True) + hc_sinkhorn_eps)
    comb = comb / (comb.sum(-2, keepdim=True) + hc_sinkhorn_eps)
li       = sum_n pre[t, n] * residual[t, n]   # FP32 accumulate
if norm_weight is not None:
    li = li.to(bf16).float()
    li = (li * rsqrt(mean(li * li) + norm_eps) * norm_weight.to(bf16).float()).to(bf16)
else:
    li = li.to(bf16)
```

Unlike `mhc_pre_sinkhorn`, the post multiplier is configurable, `eps_outside_sqrt` selects `1 / (sqrt(mean_sq) + rms_eps)` (`True`, ERNIE 5.5 Flash) versus `rsqrt(mean_sq + rms_eps)` (`False`, DeepSeek V4), and the input RMSNorm can be fused. In the fused-norm path the weighted sum is rounded to BF16 first; its RMS statistics and the norm weight both use BF16-rounded values, matching SGLang's `mhc_pre_big_fuse_with_norm_tilelang` reference semantics.

## Parameters and return value

The tables describe the public calling convention and validation requirements.

| Parameter | Type | Shape | Dtype | Default | Description and constraints |
| --- | --- | --- | --- | --- | --- |
| `residual` | `torch.Tensor` | `[T, n, D]` | `torch.bfloat16` | Required | Contiguous residual streams on an NPU, with `1 <= n <= 64`, `D >= 1`, `T >= 0`. |
| `fn` | `torch.Tensor` | `[n * (2 + n), n * D]` | `torch.float32` | Required | Contiguous projection matrix on the same device as `residual`. |
| `hc_scale` | `torch.Tensor` | `[3]` | `torch.float32` | Required | Contiguous scales for the pre, post, and comb projections on the same device as `residual`. |
| `hc_base` | `torch.Tensor` | `[n * (2 + n)]` | `torch.float32` | Required | Contiguous biases for the pre, post, and comb projections on the same device as `residual`. |
| `rms_eps` | `float` | — | — | Required | Finite positive projection RMS epsilon. |
| `hc_pre_eps` | `float` | — | — | Required | Finite non-negative offset added after the pre sigmoid. |
| `hc_sinkhorn_eps` | `float` | — | — | Required | Finite non-negative stability term for the comb softmax and Sinkhorn denominators. |
| `hc_post_mult_value` | `float` | — | — | Required | Finite multiplier applied after the post sigmoid. |
| `sinkhorn_repeat` | `int` | — | — | Required | Positive integer number of Sinkhorn normalization rounds. |
| `norm_weight` | `torch.Tensor` or `None` | `[D]` | `torch.float32`, `torch.bfloat16` | `None` | Keyword-only; optional contiguous fused RMSNorm weight on the same device as `residual`. Requires `norm_eps`. |
| `norm_eps` | `float` or `None` | — | — | `None` | Keyword-only; finite positive RMS epsilon for the fused input RMSNorm. Required when `norm_weight` is provided; if supplied without a weight, it is still validated. |
| `eps_outside_sqrt` | `bool` | — | — | `False` | Keyword-only; `True` places the RMS epsilon outside the square root. |
| `impl` | `str` | — | — | `"auto"` | Keyword-only; accepts `"auto"`, `"triton"`, or `"torch_native"`. `auto` selects `triton` with no fallback. |

| Return value | Type | Shape | Dtype | Description and constraints |
| --- | --- | --- | --- | --- |
| `post_mix` | `torch.Tensor` | `[T, n, 1]` | `torch.float32` | Newly allocated contiguous post-stream gate on the same NPU device as `residual`. |
| `comb_mix` | `torch.Tensor` | `[T, n, n]` | `torch.float32` | Newly allocated contiguous Sinkhorn-normalized residual mixing matrix on the same device. |
| `layer_input` | `torch.Tensor` | `[T, D]` | `torch.bfloat16` | Newly allocated contiguous weighted stream sum (optionally RMS-normalized) on the same device. |

Inputs are not modified. `T == 0` returns empty tensors with matching shapes, dtypes, and device; metadata is still validated.

Validation rejects non-tensor inputs, wrong dtypes, ranks, shapes, non-NPU or mismatched devices, non-contiguous tensors, `n` outside 1 to 64, non-finite or out-of-range epsilons/multipliers, non-positive/non-integer `sinkhorn_repeat`, non-bool `eps_outside_sqrt`, and `norm_weight` without `norm_eps` with clear `TypeError` or `ValueError` messages before any backend runs.

## triton backend

All kernels use FP32 arithmetic with `enable_fp_fusion=False`; `T == 0` returns before launching any kernel.

- **Single-kernel fused path (`m_pad <= 512`, i.e. `n <= 21`)**: one program per token projects the first `n` rows (pre), the next `n` rows (post), and the `n * n` comb rows into compact register accumulators: `pre` and `post` vectors of length `N_PAD`, and a `[N_PAD, N_PAD]` comb matrix. It tiles `K = n * D` by `BLOCK_K`; pre/post row tiles and the per-row comb tiles each stay within an 8192-element FP32 budget, and the row offsets (`col_load.to(tl.int64) * K`, plus the scalar comb-row base) use 64-bit arithmetic. Padded columns reuse the last valid column so masked loads keep every lane active; their results are masked out by the gate/Sinkhorn masks. The program accumulates the flattened-row square sum in FP32, normalizes the accumulators by `inv_rms`, and computes the pre/post gates, comb matrix, softmax plus `sinkhorn_repeat` Sinkhorn rounds, and the weighted stream sum with optional fused RMSNorm inside the same program. No intermediate mix/pre GM buffer or scratch allocation is used, and every `T >= 1` token uses this fused path when `grid_m == 1`.
- **Fallback path (`m_pad > 512`, i.e. `n > 21`)**: two kernels per call. A tiled projection kernel uses grid `(T, grid_m)` with `M_BLOCK <= 512` and an `M_BLOCK x BLOCK_K` FP32 tile within a 16384-element budget, storing normalized mixes; a second per-token kernel reads the mix row and computes the gates, Sinkhorn comb matrix, and layer-input stream sum. `M_PAD` can reach 8192 for `n = 64`; the projection row base uses 64-bit arithmetic.
- **Optional fused input RMSNorm**: `norm_weight` is converted to BF16 inside the kernel before multiplication, matching the previous BF16-rounded semantics without a host-side cast or temporary. `BLOCK_D` is sized so the live `N_PAD x BLOCK_D` tile stays within a 16384-element FP32 budget. When `D <= BLOCK_D`, the single-tile path keeps the BF16-rounded weighted stream sum in registers and stores the normalized result once; for larger `D`, the first pass stores the BF16-rounded sum while accumulating its square sum in registers, then a second pass reloads it, scales by `rsqrt(sum_sq / D + norm_eps)` and the BF16-rounded weight, and stores the final BF16 result. Without `norm_weight`, only the single weighting pass runs.

Scalar epsilons and the post multiplier are runtime kernel arguments (`do_not_specialize`); `hc_mult`/`M`, `hidden`/`D`, `sinkhorn_repeat`, `eps_outside_sqrt`, whether `norm_weight` is provided, and the derived tile sizes specialize kernels. Graph replay is not documented as guaranteed for `mhc_pre`.

## torch_native backend

Independent, fully tensorized FP32 PyTorch reference matching the formulas above; it does not call the Triton kernels and is not an automatic production or graph fallback.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.hyper_conn import mhc_pre

T, N, D = 4, 4, 4096
residual = torch.randn(T, N, D, dtype=torch.bfloat16, device="npu")
fn = torch.randn(N * (2 + N), N * D, dtype=torch.float32, device="npu") / (N * D) ** 0.5
hc_scale = torch.ones(3, dtype=torch.float32, device="npu")
hc_base = torch.zeros(N * (2 + N), dtype=torch.float32, device="npu")
norm_weight = torch.ones(D, dtype=torch.bfloat16, device="npu")
post_mix, comb_mix, layer_input = mhc_pre(
    residual, fn, hc_scale, hc_base,
    rms_eps=1e-6, hc_pre_eps=1e-6, hc_sinkhorn_eps=1e-6,
    hc_post_mult_value=2.0, sinkhorn_repeat=20,
    norm_weight=norm_weight, norm_eps=1e-6,
    eps_outside_sqrt=True,
    impl="auto",  # Default auto selects Triton
)
```
