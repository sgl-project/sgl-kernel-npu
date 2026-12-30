# fused_gate_sigmoid_mul_add

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Supported | Supported |
| `torch_native` | Supported | Supported |

## Signature

Omitting `impl` or passing `"auto"` selects `"triton"`.

```python
from sgl_kernel_npu.operators.activation import fused_gate_sigmoid_mul_add

def fused_gate_sigmoid_mul_add(
    hidden_states,
    gate_weight,
    shared_output,
    final_hidden_states,
    *,
    impl="auto",
):
    ...
```

## Description

Fuses shared-expert scalar gate projection, sigmoid scaling, and residual accumulation into a single in-place kernel. For inputs $H, S, R \in \mathbb{R}^{N \times D}$ and gate weight $w \in \mathbb{R}^{D}$:

$$
R_{n,j} \leftarrow R_{n,j} + S_{n,j} \cdot \sigma\left(\sum_{k=0}^{D-1} H_{n,k} w_k\right), \qquad
\sigma(z) = \frac{1}{1 + e^{-z}}.
$$

All reductions and elementwise math execute in FP32 and cast back to `final_hidden_states.dtype`.

## Parameters and return value

| Parameter | Type | Shape | Dtype | Default | Description and constraints |
| --- | --- | --- | --- | --- | --- |
| `hidden_states` | `torch.Tensor` | `[N, D]` | `torch.float32`, `torch.float16`, `torch.bfloat16` | Required | Token hidden states on NPU. `N = 0` or `D = 0` is a no-op. Non-contiguous inputs are accepted. |
| `gate_weight` | `torch.Tensor` | `[D]`, `[1, D]`, or any shape with `numel == D` | `torch.float32`, `torch.float16`, `torch.bfloat16` | Required | Shared-expert gate projection vector on the same NPU (`numel == D`); validated independently (mixed dtypes accepted). |
| `shared_output` | `torch.Tensor` | `[N, D]` | `torch.float32`, `torch.float16`, `torch.bfloat16` | Required | Ungated shared-expert MLP output on the same NPU; validated independently (mixed dtypes accepted). Non-contiguous inputs are accepted. |
| `final_hidden_states` | `torch.Tensor` | `[N, D]` | `torch.float32`, `torch.float16`, `torch.bfloat16` | Required | Routed-expert output tensor on the same NPU, updated in place (non-contiguous tensors are accepted and copied back in place). |
| `impl` | `str` | — | — | `"auto"` | Keyword-only; accepts `"auto"`, `"triton"`, or `"torch_native"`. |

Returns `None` (`final_hidden_states` is updated in place).
