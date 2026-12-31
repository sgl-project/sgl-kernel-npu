# mHC pre-mix collapse

**Autograd:** This inference-only operator detaches inputs requiring gradients before backend dispatch, even when gradient recording is enabled; gradients do not propagate through these inputs.

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `tile_kernels` | Unsupported | Supported |
| `torch_native` | Supported | Supported |

`auto` selects `tile_kernels` on ARCH35 when `tile_kernels.mhc.mhc_pre_apply_mix_fwd` and the TileLang-Ascend runtime are installed. Callers that need an explicit fallback can check `mhc_pre_apply_mix_available()` before dispatch.

## Signature

```python
from sgl_kernel_npu.operators.hyper_conn import (
    mhc_pre_apply_mix,
    mhc_pre_apply_mix_available,
)

def mhc_pre_apply_mix(streams, mix, *, impl='auto'):
    ...

def mhc_pre_apply_mix_available() -> bool:
    ...
```

## Description

Collapse residual streams with carried pre-mix weights:

`out[t, c] = sum_j mix[t, j] * streams[t, j, c]`.

Accumulation is in FP32; the result is cast to `streams.dtype`. The result is newly allocated and contiguous. Inputs are not modified. Zero rows return an empty `[0, C]` tensor.

## Parameters

| Name | Type | Default | Contract |
| --- | --- | --- | --- |
| streams | Tensor | required | Contiguous BF16 NPU tensor, shape `[T, n, C]`; `n >= 1`, `C` is a positive multiple of 128. |
| mix | Tensor | required | Contiguous FP32 tensor on the same NPU, shape `[T, n]`. |
| impl | str | 'auto' | Keyword-only: `"auto"`, `"tile_kernels"`, or `"torch_native"`. |

## Return value

| Name | Type | Contract |
| --- | --- | --- |
| output | Tensor | New contiguous `[T, C]` tensor with `streams.dtype` and `streams.device`. |

## tile_kernels

On ARCH35, lazily imports `tile_kernels.mhc.mhc_pre_apply_mix_fwd` and launches it into the allocated output. This is the DeepSeek V4.1 final stream collapse before the LM head for `hc_mult=4` and hidden size 5120. Missing TileKernels, TileLang-Ascend or a callable entry point raises a `RuntimeError`; execution errors are not retried on another backend.

## torch_native

Independent eager PyTorch reference: `(streams.float() * mix.float().unsqueeze(-1)).sum(dim=1).to(streams.dtype)`. It is used for correctness checks and is not an automatic production fallback.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.hyper_conn import mhc_pre_apply_mix

streams = torch.randn(2048, 4, 5120, device="npu", dtype=torch.bfloat16)
mix = torch.randn(2048, 4, device="npu", dtype=torch.float32).softmax(-1)
hidden = mhc_pre_apply_mix(streams, mix)
```

Build/install the current wheel and initialize the SDK first. The example demonstrates the API; it does not establish NPU accuracy, performance or model inference.

```bash
python3 -m pytest tests/python/operators/hyper_conn/test_mhc_pre_apply_mix.py \
  --impl auto --impl-ref torch_native --skip-acc-check=false --enable-perf=false -v -s -rs
```
