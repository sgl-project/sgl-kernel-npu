# store_verify_windows

Write the nine-token convolution history after each of four speculative steps. Source index step+1 begins each window. Invalid steps write zeros. Only the selected rows and steps of the intermediate cache are modified in place.

```python
from sgl_kernel_npu.operators.mamba import store_verify_windows

store_verify_windows(source, valid, cache, width, destinations, impl="auto")
```

## Inputs and outputs

Contiguous BF16 source [R,C,13], C a positive multiple of 128. Contiguous bool valid contains 4R elements. cache [slots,steps,C,9] is BF16 or FP32 with contiguous final two axes and steps >= 4. width is 4. destinations is None for the first R cache rows, or contiguous int32/int64 [R] of distinct in-range slots. All tensors are on one NPU. Returns None.

On ARCH22, `auto` selects `triton`. Use `torch_native` for the independent PyTorch reference.

## Example latency

On one ARCH22 die with CANN 9.2, the median of seven batches of 20 calls, timed with NPU events after three warm-up calls, was 172.01 µs per call with `auto` and 1187.48 µs with `torch_native` (32 × 4 rows).
