# relu2

## Hardware Support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Supported | Supported |
| `torch_native` | Supported | Supported |

## Function Signature

Omitting `impl` or passing `"auto"` selects `"triton"` without automatic fallback.

```python
from sgl_kernel_npu.operators.activation import relu2

def relu2(x, *, impl="auto"):
    ...
```

## Description

Computes `max(x, 0) ** 2` element by element. Negative values map to zero,
non-negative values are squared, NaNs propagate, and the output keeps the input dtype.

SGLang's NPU MoE runner uses this operator when a model requests the `relu2`
activation. Nemotron-H builds its non-gated MoE MLP with
`mlp_hidden_act="relu2"`; the default config gives
`moe_intermediate_size=7688` and `hidden_size=4096`, so the operator sees
grouped gmm1 outputs shaped `[tokens, 7688]` at TP1, or `[tokens, 3844]` per
rank at TP2.
[See the Nemotron-H config](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/configs/nemotron_h.py).

## Parameters and return value

| Parameter | Type | Shape | Dtype | Default | Description and constraints |
| --- | --- | --- | --- | --- | --- |
| `x` | `torch.Tensor` | Any shape, including scalars and empty tensors | `torch.float32`, `torch.float16`, `torch.bfloat16` | Required | NPU input with `torch.strided` layout; contiguous and non-contiguous views are accepted. |
| `impl` | `str` | — | — | `"auto"` | Keyword-only; accepts `"auto"`, `"triton"`, or `"torch_native"`. `auto` selects Triton. |

| Return value | Type | Shape | Dtype | Description and constraints |
| --- | --- | --- | --- | --- |
| `output` | `torch.Tensor` | Same as `x` | `x.dtype` | Newly allocated on `x.device`; the input is not modified. Empty inputs produce an empty tensor. Triton returns contiguous output; torch_native follows PyTorch's output layout. |

Dtype, layout, and device requirements are caller preconditions and are not
explicitly validated on each call.

## triton backend

- Makes the input contiguous before applying the elementwise activation.
- Computes in FP32 and casts the output to `x.dtype`.
- Processes 2048-element tiles with a grid-stride loop across the vector cores.
- Provides forward execution for inference. Set the current NPU to the device
  holding the input.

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
y = relu2(x)  # auto selects Triton; [4.0, 0.0]
reference = relu2(x, impl="torch_native")
torch.testing.assert_close(y, reference)
```
