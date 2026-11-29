# ple_window_ids

Compute eight bigram and eight trigram embedding IDs per input row. Read the current token and two preceding tokens from the padded request history. An EOS prevents an older token from contributing across the boundary. Apply the per-order XOR hash with signed 64-bit arithmetic, positive modular reduction and the per-head table offset.

```python
from sgl_kernel_npu.operators.embedding import ple_window_ids

ple_window_ids(contexts, request_rows, offsets, multipliers, sizes, head_offsets, eos, impl="auto")
```

## Inputs and outputs

contexts [B,L+2] int32/int64 with unit column stride; contiguous request_rows and offsets [R] int32/int64 index valid request rows and token positions. multipliers [3], strictly positive sizes [16] and head_offsets [16] are contiguous int64 tensors on the same NPU. Returns new int64 IDs [R,16].

On ARCH22, `auto` selects `triton`. Use `torch_native` for the independent PyTorch reference.

## Example latency

On one ARCH22 die with CANN 9.2, the median of seven batches of 20 calls, timed with NPU events after three warm-up calls, was 713.54 µs per call with `auto` and 685.85 µs with `torch_native` (8192 rows).
