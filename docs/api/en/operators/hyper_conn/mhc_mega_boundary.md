# mHC Mega boundary

**Autograd:** This inference-only operator detaches inputs requiring gradients before backend dispatch, even when gradient recording is enabled; gradients do not propagate through these inputs.

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `deep_gemm` | Unsupported | Supported (32 AI cores) |
| `torch_native` | Supported | Supported |

On ARCH35, `auto` selects `deep_gemm` when DeepGEMM-Ascend exposes `mega_mhc` and the current device has 32 AI cores. `mhc_mega_boundary_available(device)` checks the same conditions without launching a kernel. Missing dependencies, fewer than 32 cores or unsupported generations are rejected before dispatch.

## Signature

```python
from sgl_kernel_npu.operators.hyper_conn import (
    mhc_mega_boundary,
    mhc_mega_boundary_available,
)

def mhc_mega_boundary(
    x,
    residual,
    pre,
    post,
    comb,
    fn,
    scale,
    base,
    weight,
    rms_eps,
    hc_eps,
    norm_eps,
    sinkhorn_iters,
    *,
    impl='auto',
):
    ...

def mhc_mega_boundary_available(device) -> bool:
    ...
```

## Description

Fuse the DeepSeek V4.1 mHC post update, next pre-mix collapse, RMSNorm and next mixing-statistics prediction in one launch. The collapse uses the carried `pre` weights from the preceding sublayer, not the next `pre` produced from the updated residual.

```text
updated[t, k, d] = post[t, k] * x[t, d] + sum_j comb[t, j, k] * residual[t, j, d]
mixed[t, d] = sum_k pre[t, k] * updated[t, k, d]
normalized[t, d] = RMSNorm(mixed[t, :], weight, norm_eps) * weight[d]
```

The next `(next_pre, next_post, next_comb)` triplet is predicted from `updated` using `fn`, `scale`, `base`, `rms_eps`, `hc_eps` and `sinkhorn_iters`. The residual update and collapse use FP32 arithmetic; outputs preserve the input tensor dtypes described below.

## Parameters

| Name | Type | Default | Contract |
| --- | --- | --- | --- |
| x | Tensor | required | Contiguous BF16 NPU tensor, shape `[T, C]`, `T >= 1`. |
| residual | Tensor | required | Contiguous BF16 tensor on the same NPU, shape `[T, n, C]`, `n >= 1`. |
| pre | Tensor | required | Contiguous FP32 tensor, shape `[T, n]`; carried weights used by the next collapse. |
| post | Tensor | required | Contiguous FP32 tensor, shape `[T, n]`. |
| comb | Tensor | required | Contiguous FP32 tensor, shape `[T, n, n]`; `comb[j, k]` mixes old stream `j` into new stream `k`. |
| fn | Tensor | required | Contiguous FP32 projection matrix, shape `[n * (n + 2), n * C]`. |
| scale | Tensor | required | Contiguous FP32 tensor, shape `[3]`. |
| base | Tensor | required | Contiguous FP32 tensor, shape `[n * (n + 2)]`. |
| weight | Tensor | required | Contiguous BF16 RMSNorm weight, shape `[C]`. |
| rms_eps | float | required | Positive RMS epsilon for the next mixing projection. |
| hc_eps | float | required | Positive gate and Sinkhorn epsilon. |
| norm_eps | float | required | Positive RMSNorm epsilon for the normalized next input. |
| sinkhorn_iters | int | required | Positive Sinkhorn iteration count. |
| impl | str | 'auto' | Keyword-only: `"auto"`, `"deep_gemm"`, or `"torch_native"`. |

## Return value

| Name | Type | Contract |
| --- | --- | --- |
| updated | Tensor | `[T, n, C]` BF16 residual after the post update. |
| normalized | Tensor | `[T, C]` BF16 normalized next-sublayer input. |
| next_pre | Tensor | `[T, n]` FP32 pre weights predicted from `updated`. |
| next_post | Tensor | `[T, n]` FP32 post gates predicted from `updated`. |
| next_comb | Tensor | `[T, n, n]` FP32 mixing matrix predicted from `updated`. |

The final three tensors are returned as the tuple `(next_pre, next_post, next_comb)`.

## deep_gemm

Uses the DeepGEMM-Ascend `deep_gemm.mega_mhc` callable. The Ascend backend requires ARCH35 and 32 AI cores. The optional `y_fp8` / `y_gemm_sf` handoff outputs are not exposed by this operator. Execution errors are not retried on `torch_native`.

## torch_native

Independent eager PyTorch reference composed from `mhc_post_dpskv4` and `mhc_pre_dpskv4` references, followed by FP32 RMSNorm. It is used for correctness checks and is not an automatic production or graph-capture fallback.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.hyper_conn import mhc_mega_boundary

t, n, c = 4, 4, 5120
x = torch.randn(t, c, device="npu", dtype=torch.bfloat16)
residual = torch.randn(t, n, c, device="npu", dtype=torch.bfloat16)
pre = torch.sigmoid(torch.randn(t, n, device="npu", dtype=torch.float32))
post = 2 * torch.sigmoid(torch.randn(t, n, device="npu", dtype=torch.float32))
comb = torch.randn(t, n, n, device="npu", dtype=torch.float32).softmax(-1)
fn = torch.randn(n * (n + 2), n * c, device="npu", dtype=torch.float32) * 0.01
scale = torch.tensor([0.1, 0.2, 0.3], device="npu", dtype=torch.float32)
base = torch.zeros(n * (n + 2), device="npu", dtype=torch.float32)
weight = torch.ones(c, device="npu", dtype=torch.bfloat16)
updated, normalized, (next_pre, next_post, next_comb) = mhc_mega_boundary(
    x, residual, pre, post, comb, fn, scale, base, weight, 1e-6, 1e-6, 1e-6, 20
)
```

Build/install the current wheel and initialize the SDK first. The example demonstrates the API; it does not establish NPU accuracy, performance or model inference.

```bash
python3 -m pytest tests/python/operators/hyper_conn/test_mhc_mega_boundary.py \
  --impl auto --impl-ref torch_native --skip-acc-check=false --enable-perf=false -v -s -rs
```
