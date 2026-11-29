# ple_gate

Compute the Qwen PLE gate for four streams. Each key and query uses Gemma RMSNorm with a learned offset from one. Cast both to BF16 before their dot product, divide by the square root of 2560, and apply the signed square root and sigmoid. Multiply the value by the gate and normalize that BF16 result for the short convolution.

```python
from sgl_kernel_npu.operators.elementwise import ple_gate

ple_gate(key, value, hidden, norm_key_w, norm_query_w, norm_conv_w, eps, impl="auto")
```

## Inputs and outputs

key, hidden [R,10240]; value [R,2560]; three weights [10240], all BF16 on one NPU. Hidden and weights are contiguous; key and value require unit column stride. Returns two new [R,10240] BF16 tensors, including when R is zero.

On ARCH22, `auto` selects `triton`. Use `torch_native` for the independent PyTorch reference.

## Example latency

On one ARCH22 die with CANN 9.2, the median of seven batches of 20 calls, timed with NPU events after three warm-up calls, was 78.10 µs per call with `auto` and 712.39 µs with `torch_native` (128 rows).
