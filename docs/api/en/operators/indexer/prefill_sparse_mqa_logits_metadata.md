# prefill_sparse_mqa_logits_metadata

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `deepgemm` | Unsupported | Supported |
| `torch_native` | Unsupported | Supported |

## Signature

```python
from sgl_kernel_npu.operators.indexer import prefill_sparse_mqa_logits_metadata

def prefill_sparse_mqa_logits_metadata(starts, ends, num_keys, blocks, block_size, *, impl="auto"):
    ...
```

## Description

Build the schedule for [prefill_sparse_mqa_logits](prefill_sparse_mqa_logits.md). For `L = ends[r] - starts[r]` visible keys and block size S, the first `min(B, ceil(L / S))` block IDs must be strictly increasing and in range. The remaining entries are padding.

Use absolute block IDs in the gathered buffer. Add `starts[r] // S` to each valid request-local block ID, keeping the original IDs for [restore_mqa_indices](restore_mqa_indices.md). In the example, local block 9 of the second request becomes block 25. It covers gathered keys 200 to 202 because the end is exclusive.

## Parameters and return value

Use contiguous tensors on the same Ascend 950 NPU.

| Parameter | Type | Shape | Dtype | Default | Description and constraints |
| --- | --- | --- | --- | --- | --- |
| `starts` | `torch.Tensor` | `[R]` | `int32` | Required | Inclusive offsets into the gathered keys, one per query row. |
| `ends` | `torch.Tensor` | `[R]` | `int32` | Required | Exclusive offsets. Each row satisfies `0 <= starts[r] <= ends[r] <= N`. |
| `num_keys` | `int` | — | — | Required | Total gathered row count N, including padding. Pass `kv[0].size(0)`. Both N and R must be positive and fit in signed INT32. |
| `blocks` | `torch.Tensor` | `[R, B]` | `int32` | Required | Absolute block IDs for R query rows, with `1 <= B <= 4096` and `B * S < 65536`. |
| `block_size` | `int` | — | — | Required | S is 8 or 16 keys per block. |
| `impl` | `str` | — | — | `"auto"` | Keyword-only. `"auto"` selects `"deepgemm"`. |

| Return value | Type | Shape | Dtype | Description and constraints |
| --- | --- | --- | --- | --- |
| `metadata` | `object` | — | — | Opaque schedule with the block capacity B and block size S. Pass it directly to sparse scoring. |

## deepgemm backend

DeepGEMM uses 16-bit output offsets. Require `1 <= B <= 4096` and `B * S < 65536`. The maximum B is 4096 for S = 8 and 4095 for S = 16.

Requires DeepGEMM-Ascend with `get_sparse_mqa_logits_metadata`. Reuse the schedule across layers that share the same row bounds, key count, block selection, block size and active core count. Rebuild it when any of these change.

## torch_native backend

Stores row bounds and absolute block IDs for the reference scorer. Use the same backend for metadata and scoring.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.indexer import prefill_sparse_mqa_logits_metadata

starts = torch.tensor([0, 128], dtype=torch.int32, device="npu")
ends = starts + 75
local = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 9]], dtype=torch.int32, device="npu")
blocks = local + (starts // 8)[:, None]
plan = prefill_sparse_mqa_logits_metadata(
    starts, ends, num_keys=256, blocks=blocks, block_size=8, impl="auto"
)
```
