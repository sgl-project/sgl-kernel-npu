# multimax

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Supported | Supported |
| `torch_native` | Supported | Supported |

## Signature

The default option is `auto`, currently registered to the same entry point as
`triton`. Omitting `impl` or passing `"auto"` selects Triton.

```python
from sgl_kernel_npu.operators.activation import multimax


def multimax(x, ranges, ts, *, impl="auto"): ...
```

## Description

Applies the MultiMax piecewise transform to ERNIE 5.5 Flash logits after the LM Head, without normalization:

```text
y = x + t0 * relu(r0 - x)
      + t1 * relu(x - r1)
      + t2 * relu(r2 - x)^2
      + t3 * relu(x - r3)^2
```

All four branches read the original `x`; `relu(z) = max(z, 0)`. `ranges` holds the four thresholds `r0..r3` and `ts` the four coefficients `t0..t3`.

For `bfloat16` input, every primitive is rounded to bfloat16 precision (round-to-nearest-even) before the next step, in this order:

```text
a0 = R(relu(r0 - x))    a1 = R(relu(x - r1))
a2 = R(relu(r2 - x))    a3 = R(relu(x - r3))

y = R(x + R(t0 * a0))
y = R(y + R(t1 * a1))
y = R(y + R(t2 * R(a2 * a2)))
y = R(y + R(t3 * R(a3 * a3)))
```

Here `R(z)` is the FP32 to BF16 to FP32 round trip. This chain is bit-identical to the SGLang CUDA implementation and the eager spelling. `float32` input skips the extra rounding and keeps all intermediates in FP32.

The output has the same shape and dtype as `x`, and the input is not modified. Scalar, empty and non-contiguous inputs are supported; empty input returns an empty tensor of the same shape.

## Parameters and return value

The tables describe the recommended calling convention and current implementation requirements. The public operator validates the tensor arguments before dispatch.

| Parameter | Type | Shape | Dtype | Default | Description and constraints |
| --- | --- | --- | --- | --- | --- |
| `x` | `torch.Tensor` | Any shape, including scalar `()` and empty tensors | `torch.bfloat16`, `torch.float32` | Required | Logits on an NPU; contiguous and non-contiguous views are accepted, and `torch.strided` layout is a caller precondition. A non-tensor `x` raises `TypeError`; non-NPU devices and other dtypes raise `ValueError`. |
| `ranges` | `torch.Tensor` | `(4,)` | `torch.bfloat16` | Required | Contiguous tensor on the same NPU as `x`, holding thresholds `r0, r1, r2, r3` in order; `torch.strided` layout is a caller precondition. A non-tensor raises `TypeError`; another dtype, shape, non-contiguous storage or device raises `ValueError`. |
| `ts` | `torch.Tensor` | `(4,)` | `torch.bfloat16` | Required | Contiguous tensor on the same NPU as `x`, holding coefficients `t0, t1, t2, t3` in order; `torch.strided` layout is a caller precondition. Validation errors match `ranges`. |
| `impl` | `str` | — | — | `"auto"` | Keyword-only; accepts `"auto"`, `"triton"`, or `"torch_native"`. `auto` selects Triton. |

| Return value | Type | Shape | Dtype | Description and constraints |
| --- | --- | --- | --- | --- |
| `output` | `torch.Tensor` | Same as `x` | `x.dtype` | Newly allocated on `x.device`; inputs are not modified. Empty inputs produce an empty tensor. Triton returns a contiguous output; `torch_native` starts from `x.clone()`, preserving the strides of dense views such as transposes and returning a contiguous tensor for views with gaps. |

Non-tensor arguments raise `TypeError`; dtype, shape, contiguity and device violations for tensor arguments raise `ValueError`. The `torch.strided` layout requirement for `x`, `ranges` and `ts` is a caller precondition and is not explicitly validated on each call.

## triton backend

- Computes the whole transform in a single fused kernel, including the ordered BF16 round-to-nearest-even rounding described above, so results are bit-identical to the eager spelling.
- Accepts non-contiguous `x` and returns a contiguous output tensor with the same shape and dtype.
- Empty input returns an empty tensor without launching a kernel.
- Provides forward execution for inference. Set the current NPU to the device holding the inputs.

## torch_native backend

- An eager PyTorch composition of `relu`, multiply, add and square; BF16 tensor operations round to BF16 after each primitive, making it an independent reference.
- Does not call the Triton kernel.
- Starts from `x.clone()`; dense non-contiguous views such as transposes keep their strides, while views with gaps return a contiguous tensor.

## Example

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.activation import multimax

x = torch.randn(4, 32768, dtype=torch.bfloat16, device="npu")
ranges = torch.tensor([-2.0, 1.0, -1.0, 2.0], dtype=torch.bfloat16, device="npu")
ts = torch.tensor([0.5, -0.25, 0.75, 0.125], dtype=torch.bfloat16, device="npu")

out = multimax(x, ranges, ts)  # auto selects triton
```
