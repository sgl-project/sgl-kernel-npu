# relu2

## Hardware Support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `ops-nn` | Supported | Supported |
| `torch_native` | Supported | Supported |

## Function Signature

Omitting `impl` or passing `"auto"` selects `"ops-nn"`, without automatic
fallback.

```python
from sgl_kernel_npu.operators.activation import relu2


def relu2(x, *, impl="auto"): ...
```

## Description

Computes `max(x, 0) ** 2` element by element. Negative values map to zero,
non-negative values are squared, NaNs propagate, and the output keeps the input dtype.

SGLang's NPU MoE runner uses this operator when a model requests the `relu2`
activation.

## Parameters and return value

| Parameter | Type | Shape | Dtype | Default | Description and constraints |
| --- | --- | --- | --- | --- | --- |
| `x` | `torch.Tensor` | Any shape, including scalars and empty tensors | `torch.float32`, `torch.float16`, `torch.bfloat16` | Required | NPU input with `torch.strided` layout; contiguous and non-contiguous views are accepted. |
| `impl` | `str` | — | — | `"auto"` | Keyword-only; accepts `"auto"`, `"ops-nn"`, or `"torch_native"`. `auto` selects `ops-nn`. |

| Return value | Type | Shape | Dtype | Description and constraints |
| --- | --- | --- | --- | --- |
| `output` | `torch.Tensor` | Same as `x` | `x.dtype` | Newly allocated on `x.device`; the input is not modified. Empty inputs produce an empty tensor. `ops-nn` returns contiguous output; `torch_native` follows PyTorch's output layout. |

The `ops-nn` backend validates device and dtype in C++.

## ops-nn backend

- Bridges to the CANN built-in `aclnnSquaredRelu` operator in `libopapi.so`
  (`torch.ops.npu.relu2`, built for `arch22` and `arch35`).
- Normalizes the input to contiguous storage and allocates a contiguous output
  because `aclnnSquaredRelu` requires contiguous output and can fail on strided views.
- Returns an empty contiguous tensor immediately when `x.numel() == 0`.
- Uses the ACLNN workspace reported by `aclnnSquaredReluGetWorkspaceSize`
  (16 MB for non-empty inputs on A3 and 950PR), allocated via PyTorch's NPU caching allocator.

## torch_native backend

- Uses independent PyTorch operations, computing `relu(x) ** 2` in FP32 and
  casting the result to `x.dtype`.
- Supports non-contiguous inputs; the output layout follows PyTorch operations.

## Example

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.activation import relu2

x = torch.tensor([2.0, -4.0], device="npu", dtype=torch.bfloat16)
y = relu2(x)  # auto selects ops-nn; [4.0, 0.0]
reference = relu2(x, impl="torch_native")
torch.testing.assert_close(y, reference)
```
