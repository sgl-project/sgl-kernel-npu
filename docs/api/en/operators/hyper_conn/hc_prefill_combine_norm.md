# hc_prefill_combine_norm

For each of four residual streams compute 2 * sigmoid(injection_logits / 4), multiply the block output by this gate and add the original residual. Round to BF16 before computing the per-stream RMS normalization and multiplying by 1 + norm_weight.

```python
from sgl_kernel_npu.operators.hyper_conn import hc_prefill_combine_norm

hc_prefill_combine_norm(residual, block_output, injection_logits, norm_weight, eps, hc_count, impl="auto")
```

## Inputs and outputs

residual [R,10240] and block_output [R,2560] BF16; injection_logits [R,4] FP32. These tensors have unit column stride. norm_weight has 2560 shared or 10240 per-stream BF16 values and is contiguous. hc_count is 4. All tensors are on the same NPU. Returns combined and normalized BF16 tensors, both [R,10240].

On ARCH22, `auto` selects `triton`. Use `torch_native` for the independent PyTorch reference.

## Example latency

On one ARCH22 die with CANN 9.2, the median of seven batches of 20 calls, timed with NPU events after three warm-up calls, was 78.19 µs per call with `auto` and 336.21 µs with `torch_native` (512 rows).
