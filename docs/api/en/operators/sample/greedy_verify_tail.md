# greedy_verify_tail

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Supported | Not verified |
| `torch_native` | Supported | Not verified |

## Signature

```python
from sgl_kernel_npu.operators.sample import greedy_verify_tail

greedy_verify_tail(candidates, target_predict, draft_tokens, prefix_lens, *, impl="auto")
```

## Description

Given target predictions already resolved to global token IDs, accept the longest prefix matching `candidates[:, 1:]` against `target_predict[:, :-1]`. Append the target token at the first mismatch, or the final target token if all drafts match. Fill every later column with zero. This operation does not perform sampling, cross-rank synchronization, simulated acceptance, length capping or KV writes.

## Parameters and return values

All inputs share one device. Token matrices have unit column stride; their row strides may differ. `B` may be zero, `2 <= W <= 16`.

| Parameter | Type and shape | Meaning |
| --- | --- | --- |
| `candidates` | int64 `[B, W]` | Current token followed by the proposed tokens to compare. |
| `target_predict` | int64 `[B, W]` | Greedy target choices. |
| `draft_tokens` | int64 `[B, W-1]` | Values copied into the accepted output prefix, often `candidates[:, 1:]`. |
| `prefix_lens` | int32 or int64 `[B]` | Sequence lengths before verification. |
| `impl` | str | `auto` selects `triton`; use `torch_native` for the reference. |

The six new tensors in order are the matching draft counts (int32), bonus tokens (int64), zero trim counts (int32), accepted lengths including the bonus (int32), sequence lengths after appending the accepted tokens (prefix dtype), and output tokens (int64). The first five have shape `[B]`, the last `[B, W]`. Updated lengths must fit the prefix dtype.

## Example

```python
import torch
from sgl_kernel_npu.operators.sample import greedy_verify_tail

ids = torch.tensor([[10, 11, 12, 13]], device="npu")
target = torch.tensor([[11, 24, 13, 14]], device="npu")
prefix = torch.tensor([50], device="npu")
correct, bonus, trim, accepted, updated, tokens = greedy_verify_tail(ids, target, ids[:, 1:], prefix)
assert tokens.tolist() == [[11, 24, 0, 0]]
assert updated.tolist() == [52]
```
