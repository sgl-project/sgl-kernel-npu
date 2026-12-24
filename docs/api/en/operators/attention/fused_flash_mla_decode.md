# fused_flash_mla_decode

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| flash_mla | Unsupported | Unverified |
| torch_native | Unverified | Unverified |

## Signature

```python
from sgl_kernel_npu.operators.attention import fused_flash_mla_decode

fused_flash_mla_decode(q, k_cache, indices, topk_length, positions, cos_sin_cache, *, softmax_scale, sinks=None, extra_k_cache=None, extra_indices=None, extra_topk_length=None, live_rows=None, enable_q_norm=False, rms_norm_eps=0.0, n_wv_group=8, impl='auto')
```

## Description

Apply optional per-head RMS normalization, interleaved RoPE on the last 64 channels, and sparse attention over both pools. Each selected row supplies both K and V. A sink adds one logit with a zero value. Apply inverse RoPE to the result and group heads. For every 32 channels, divide by `2^ceil(log2(max(amax, 1e-4)/448))` and round to E4M3. Zero both outputs for rows with no valid indices in either pool's prefix or with `live_rows=False`.

## Parameters

Use contiguous tensors on the same NPU.

| Parameter | Type and shape | Constraints |
| --- | --- | --- |
| q | BF16 [T,H,512] | Raw Q, T > 0, H = 64 or 128, contiguous within each token |
| k_cache | uint8 / int8 / E4M3 [P,B,1,528] | B > 1. 512 E4M3 bytes followed by 16 UE8M0 scales |
| indices | int32 [T,K] / [T,1,K] | Physical row IDs or -1 holes. K > 0. Automatically padded to a multiple of 64 with -1 |
| topk_length | int32 [T] / [T,1] | Valid prefix length in [0,K] |
| positions | int32 / int64 [T] / [T,1] | Position IDs in [0,L) |
| cos_sin_cache | FP32 [L,64] | 32 cosines followed by 32 sines |
| softmax_scale | float | Multiplier on QK logits |
| sinks | FP32 [H] | Optional per-head logits, default None |
| extra_k_cache | uint8 / int8 / E4M3 [P2,B2,1,528 or 288] | Default None. B2 > 1. 288-byte rows use 256 E2M1 bytes (low nibble first) and 32 E4M3 scales |
| extra_indices, extra_topk_length | int32 | Default None. Same rules as the first pool with independent K. Supply all three extra arguments together |
| live_rows | bool [T] / [T,1] | False clears both outputs for that row. Default None |
| enable_q_norm, rms_norm_eps | bool, float | False and 0.0. Set positive epsilon when enabling norm |
| n_wv_group | int | G divides H, default 8 |
| impl | str | `auto` → `flash_mla`, `flash_mla`, `torch_native` |

## Return value

| Output | Type and shape | Meaning |
| --- | --- | --- |
| out_fp8 | E4M3 [T,G,H*512/G] | Grouped output |
| out_sf | int16 [T,G,H*8/G] | MN-major, two UE8M0 bytes per word, token stride 1 |

## flash_mla

Install the Ascend build of [FlashMLA](https://github.com/deepseek-ai/FlashMLA/tree/98cea9223f942d0dac14e19a7151da860207d169) with fused decode on a full 32-core Ascend 950. The wheel is loaded on first use. Pass in-range physical rows and positions. The operator reads its inputs and allocates both outputs.

## torch_native

The independent CPU reference transfers results back to the input device. Use it for correctness checks.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.attention import fused_flash_mla_decode

q = torch.ones(1, 64, 512, dtype=torch.bfloat16, device="npu")
kv = torch.full((1, 128, 1, 528), 127, dtype=torch.uint8, device="npu")
kv[..., :512] = 56  # E4M3 1.0
pos = torch.zeros(1, device="npu", dtype=torch.int32)
ids = torch.arange(128, device="npu", dtype=torch.int32)[None]
table = torch.zeros(1, 64, device="npu")
table[:, :32] = 1
out, sf = fused_flash_mla_decode(
    q, kv, ids, pos + 128, pos, table, softmax_scale=512**-0.5, impl="auto"
)
```
