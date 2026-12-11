# build_qsa_fia_mask

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Supported | Supported |
| `torch_native` | Supported | Supported |

## Signature

```python
from sgl_kernel_npu.operators.attention import build_qsa_fia_mask

build_qsa_fia_mask(compact_indices, visible_lens, kv_length, mask_width, workspace, *, impl="auto")
```

The default, `auto`, selects `triton`.

## Description

Build a token mask for FIA from logical block IDs. For visible length L (clamped to [0, kv_length]), open the four tokens of each selected block below L // 4, plus tokens from 4 * (L // 4) through L − 1. If no token is selected, open token zero and return a false flag so the caller can discard that row's attention output.

## Parameters and return values

All tensors are on the same NPU.

| Parameter | Type and shape | Meaning and constraints |
| --- | --- | --- |
| `compact_indices` | int32 [T, K] | One row per query. Negative or invisible block IDs are ignored. Triton supports up to 512 block IDs per query (K ≤ 512). |
| `visible_lens` | int32/int64 [T] | Contiguous visible token counts. |
| `kv_length` | int | Positive number of KV tokens. |
| `mask_width` | int | Output columns including padding, at least kv_length. |
| `workspace` | QSAFIAMaskWorkspace | Allocate on the input device for at least T rows, T * round_up(mask_width, 32) bytes and round_up(K + 1, 8) update columns. |
| `impl` | str | Keyword-only, one of `"auto"`, `"triton"`, `"torch_native"`. |

| Return value | Meaning |
| --- | --- |
| bool [T, mask_width] | True excludes a token. This view expires on workspace reuse. |
| bool [T] | True if the row has a real selection. Consume before reusing the workspace. |

## triton backend

Writes the mask and selection flags into caller-owned scratch on the current stream. Reuse the scratch sequentially.

## torch_native backend

Builds the same boolean mask with PyTorch indexing.

## Example

```python
import torch
from sgl_kernel_npu.operators.attention import QSAFIAMaskWorkspace, build_qsa_fia_mask

ids = torch.tensor([[1, -1]], device="npu", dtype=torch.int32)
visible = ids.new_tensor([10])
workspace = QSAFIAMaskWorkspace(ids.device, 1, 32, 8)
mask, selected = build_qsa_fia_mask(ids, visible, 10, 32, workspace)
assert (~mask[0]).nonzero().flatten().tolist() == [4, 5, 6, 7, 8, 9]
```
