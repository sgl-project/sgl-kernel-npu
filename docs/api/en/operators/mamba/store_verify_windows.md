# store_verify_windows

Store PLE short-convolution history for four speculative verification steps.
For each row and zero-based step `s`, copy `source[row, :, s+1:s+10]` into the
corresponding cache slot at step `s`. Invalid steps write zeros. Other slots
and later steps are untouched. Acceptance updates the final state separately.

## Interface

```python
import torch
from sgl_kernel_npu.operators.mamba import store_verify_windows

source = torch.randn(1, 10240, 13, device="npu", dtype=torch.bfloat16)
valid = torch.tensor([[True, True, True, False]], device="npu")
cache = torch.empty(1, 4, 10240, 9, device="npu", dtype=torch.float32)
store_verify_windows(source, valid, cache, 4, None, impl="auto")
```

## Parameters

All tensors must be on the same NPU. The operation updates `cache` in place and returns `None`.

| Parameter | Description |
| --- | --- |
| `source` | Contiguous BF16 `[R, C, 13]`. C is a positive multiple of 128. |
| `valid` | Contiguous boolean mask with `4 * R` elements in row-major order. |
| `cache` | BF16 or FP32 `[slots, steps, C, 9]`. At least four steps and contiguous last two axes. Windows must not overlap across slots or steps. Padding is allowed. |
| `width` | Must be 4. |
| `destinations` | `None` writes the first R slots. Otherwise supply a contiguous int32 or int64 tensor `[R]` with distinct, in-range slot indices. |
| `skip_slot_zero` | Keyword only. Defaults to `False`. When enabled, explicit zero indices may repeat and leave slot 0 untouched. Other indices must remain distinct. No effect when `destinations=None`. |
| `impl` | Keyword only. Defaults to `auto`. |

## Backends

| Architecture | Default (`auto`) | Reference |
| --- | --- | --- |
| A3 (ARCH22) | `triton` | `torch_native` |
| A5 (ARCH35) | `triton` | `torch_native` |
