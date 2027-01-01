# fused_flash_mla_decode

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| flash_mla | Unsupported | Supported |
| torch_native | Supported | Supported |

## Signature

```python
from sgl_kernel_npu.operators.attention import fused_flash_mla_decode

fused_flash_mla_decode(q, k_cache, indices, topk_length, positions, cos_sin_cache, *, softmax_scale, sinks=None, extra_k_cache=None, extra_indices=None, extra_topk_length=None, live_rows=None, enable_q_norm=False, rms_norm_eps=0.0, n_wv_group=8, impl='auto')
```

## Description

Fused decode operator combining optional per-head Q RMSNorm, interleaved Q RoPE on the last 64 channels, sparse paged decode attention over up to two quantized KV pools (528-byte FP8+UE8M0 and 288-byte FP4+E4M3), inverse O RoPE, and per-32 E4M3 quantization with packed MN-major UE8M0 scale factors. Rows with no valid KV across either pool's active prefix (including all-`-1` hole prefixes) or with `live_rows=False` have both outputs cleared to zero.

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
| out_fp8 | E4M3 [T,G,H*512/G] | Grouped quantized attention output |
| out_sf | int16 [T,G,H*8/G] | MN-major packed UE8M0 scale factors (two bytes per int16, token stride 1) |
