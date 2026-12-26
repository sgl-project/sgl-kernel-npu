# gathered_shards_to_fp32

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Supported | Supported |
| `torch_native` | Supported | Supported |

## Signature

Omitting `impl` or passing `"auto"` selects `"triton"` without automatic fallback.

```python
from sgl_kernel_npu.operators.activation import gathered_shards_to_fp32

def gathered_shards_to_fp32(gathered, output, *, impl="auto"):
    ...
```

## Description

Permutes, crops, and casts rank-major all-gathered vocabulary shards of shape
`[world, num_tokens, shard_width]` into a vocab-major FP32 tensor of shape
`[num_rows, vocab_size]` in-place into `output` in a single pass.

SGLang uses this operator in `LogitsProcessor` (`gathered_shards_to_float32`)
and `--lm-head-vp-size` (`row_all_to_all`) to fuse shard permutation, padding
cropping, and BF16/FP16-to-FP32 conversion.

## Parameters and return value

| Parameter | Type | Shape | Dtype | Default | Description and constraints |
| --- | --- | --- | --- | --- | --- |
| `gathered` | `torch.Tensor` | `[world, num_tokens, shard_width]` | `torch.bfloat16`, `torch.float16`, `torch.float32` | Required | Rank-major gathered vocab shards on NPU. |
| `output` | `torch.Tensor` | `[num_rows, vocab_size]` | `torch.float32` | Required | Pre-allocated row-contiguous (`stride(1) == 1`) output tensor on the same NPU, with `num_rows <= num_tokens` and `vocab_size <= world * shard_width`. |
| `impl` | `str` | — | — | `"auto"` | Keyword-only; accepts `"auto"`, `"triton"`, or `"torch_native"`. `auto` selects Triton. |

| Return value | Type | Shape | Dtype | Description and constraints |
| --- | --- | --- | --- | --- |
| `output` | `torch.Tensor` | `[num_rows, vocab_size]` | `torch.float32` | Returns the same `output` tensor populated in-place. Empty `num_rows == 0` or `vocab_size == 0` returns immediately. |

Invalid tensor rank, non-FP32 `output`, non-row-contiguous `output`, or
out-of-bounds `num_rows` / `vocab_size` raise `ValueError`.

## triton backend

- Launches a persistent 1D grid bounded by `num_vectorcore` (`get_device_properties()`).
- Iterates over `(row, shard)` pairs with `BLOCK_SIZE=16384` contiguous vector DMA loads and stores, avoiding cross-shard gather indexing.

## torch_native backend

- Uses PyTorch `permute`, `reshape`, slice, `.float()`, and `output.copy_()`.

## Example

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.activation import gathered_shards_to_fp32

gathered = torch.randn((8, 16, 16160), device="npu", dtype=torch.bfloat16)
out = torch.empty((16, 129280), device="npu", dtype=torch.float32)
y = gathered_shards_to_fp32(gathered, out)
ref = gathered_shards_to_fp32(gathered, torch.empty_like(out), impl="torch_native")
torch.testing.assert_close(y, ref, rtol=0, atol=0)
```
