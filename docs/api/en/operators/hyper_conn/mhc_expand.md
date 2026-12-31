# mHC stream expansion

**Autograd:** This inference-only operator detaches inputs requiring gradients before backend dispatch, even when gradient recording is enabled; gradients do not propagate through these inputs.

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `tile_kernels` | Unsupported | Supported |
| `torch_native` | Supported | Supported |

`auto` selects `tile_kernels` on ARCH35 when `tile_kernels.mhc.expand_to_mhc_fwd` and the TileLang-Ascend runtime are installed. Callers that need an explicit fallback can check `mhc_expand_available()` before dispatch.

## Signature

```python
from sgl_kernel_npu.operators.hyper_conn import mhc_expand, mhc_expand_available

def mhc_expand(x, hc_mult=4, *, impl='auto'):
    ...

def mhc_expand_available() -> bool:
    ...
```

## Description

Expand a 2-D BF16 token activation into `hc_mult` identical residual streams:

`out[t, k, c] = x[t, c]` for `k` in `[0, hc_mult)`.

The result is newly allocated and contiguous. Inputs are not modified. Zero rows return an empty `[0, hc_mult, C]` tensor.

## Parameters

| Name | Type | Default | Contract |
| --- | --- | --- | --- |
| x | Tensor | required | Contiguous BF16 NPU tensor, shape `[T, C]`; `C` is a positive multiple of 128. |
| hc_mult | int | 4 | Positive number of output streams. |
| impl | str | 'auto' | Keyword-only: `"auto"`, `"tile_kernels"`, or `"torch_native"`. |

## Return value

| Name | Type | Contract |
| --- | --- | --- |
| output | Tensor | New contiguous `[T, hc_mult, C]` tensor with `x.dtype` and `x.device`. |

## tile_kernels

On ARCH35, lazily imports `tile_kernels.mhc.expand_to_mhc_fwd` and launches it into the allocated output. This is the DeepSeek V4.1 prefill expansion path for row counts at least 2048, `hc_mult=4`, and hidden size 5120. Missing TileKernels, TileLang-Ascend or a callable entry point raises a `RuntimeError`; execution errors are not retried on another backend.

## torch_native

Independent eager PyTorch reference: `x.unsqueeze(1).expand(-1, hc_mult, -1).contiguous()`. It is used for correctness checks and is not an automatic production fallback.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.hyper_conn import mhc_expand

x = torch.randn(2048, 5120, device="npu", dtype=torch.bfloat16)
streams = mhc_expand(x, 4)
```

Build/install the current wheel and initialize the SDK first. The example demonstrates the API; it does not establish NPU accuracy, performance or model inference.

```bash
python3 -m pytest tests/python/operators/hyper_conn/test_mhc_expand.py \
  --impl auto --impl-ref torch_native --skip-acc-check=false --enable-perf=false -v -s -rs
```
