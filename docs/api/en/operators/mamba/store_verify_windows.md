# store_verify_windows

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Supported | Supported |
| `torch_native` | Supported | Supported |

## Signature

`auto` selects `triton`.

```python
from sgl_kernel_npu.operators.mamba import store_verify_windows


def store_verify_windows(
    source, valid, cache, width, destinations, *, skip_slot_zero=False, impl="auto"
): ...
```

## Description

Store PLE short-convolution history for four speculative verification steps.
For each row and zero-based step `s`, copy `source[row, :, s+1:s+10]` into the
corresponding cache slot at step `s`. Invalid steps write zeros. Other slots
and later steps are untouched. Acceptance updates the final state separately.

## Parameters and return value

All tensors must be on the same NPU. The operator updates `cache` in place.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `source` | Tensor | Required | Contiguous BF16 `[R, C, 13]`. C is a positive multiple of 128. |
| `valid` | Tensor | Required | Contiguous bool mask shaped `[R, 4]` or `[4 * R]` in row-major order. Element `4 * row + s` controls step `s` of that row. |
| `cache` | Tensor | Required | BF16 or FP32 `[slots, steps, C, 9]`. At least four steps and contiguous last two axes. Windows must not overlap across slots or steps. Padding is allowed. |
| `width` | int | Required | Must be 4. |
| `destinations` | Tensor or None | Required | `None` writes the first R slots. Otherwise supply a contiguous int32 or int64 tensor `[R]` with distinct, in-range slot indices. |
| `skip_slot_zero` | bool | `False` | For indexed writes, skip every destination 0 even for valid steps. Repeated zeros are allowed when enabled. Direct writes still use slot 0. |
| `impl` | str | `"auto"` | Select `auto`, `triton` or `torch_native`. |

| Return | Type | Description |
| --- | --- | --- |
| `None` | NoneType | Read the updated windows from `cache`. |

## triton backend

One kernel gathers all four overlapping windows, masks invalid steps and writes them using the slot and step strides of `cache`.

## torch_native backend

The PyTorch reference uses `unfold` and `where`, then copies the windows directly or assigns them by index. With `skip_slot_zero=True`, it filters out explicit zero indices before assignment.

## Example

```python
import torch
from sgl_kernel_npu.operators.mamba import store_verify_windows

source = torch.randn(1, 10240, 13, device="npu", dtype=torch.bfloat16)
valid = torch.tensor([[True, True, True, False]], device="npu")
cache = torch.empty(1, 4, 10240, 9, device="npu", dtype=torch.float32)
store_verify_windows(source, valid, cache, 4, None, impl="auto")
```
