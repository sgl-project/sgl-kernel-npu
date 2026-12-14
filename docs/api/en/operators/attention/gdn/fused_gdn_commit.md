# fused_gdn_commit

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `tilelang` | Supported | Supported |
| `torch_native` | Supported | Supported |

## Signature

The default option is `auto`, which selects `tilelang` on `Generation.ARCH35` (`TileLang-Ascend`) and `Generation.ARCH22` (`tilelang-mlir-ascend` / NPUIR) when available (unless disabled via `SGL_NPU_DISABLE_TILELANG=1`, `SGL_NPU_DISABLE_FUSED_GDN_COMMIT_TILELANG=1`, or `SGL_NPU_DISABLE_FUSED_GDN_VERIFY_TILELANG=1`), falling back transparently to `torch_native`.

```python
from sgl_kernel_npu.operators.attention.gdn import fused_gdn_commit


def fused_gdn_commit(
    ssm_states_all,
    rec_k_all,
    rec_v_all,
    rec_g_all,
    dst_slots,
    last_steps,
    *,
    track_slots=None,
    track_steps=None,
    impl="auto",
): ...
```

## Description

Commits accepted speculative GDN states across all linear-attention layers in place via a single persistent launch on Ascend 950 (`arch35`) and Ascend 910B/A2/A3 (`arch22`):
$$S_{\text{last}} = \exp(G_{\text{last}}) \cdot S_0 + \sum_{t=0}^{\text{last}} \exp(G_{\text{last}} - G_t)\, v_t k_t^\top$$
When `track_slots` and `track_steps` are provided, also snapshots the intermediate Radix Cache page-boundary state $S_{\text{track}}$ from entering state $S_0$ into `ssm_states_all[:, track_slots[b]]` before overwriting `dst_slots[b]`.

Invalid-slot handling (skipping semantics are consistent across `tilelang` on `arch35`/`arch22` and `torch_native`; zero host-device synchronization / ACLGraph safety applies only to `tilelang` on `arch35`/`arch22`, whereas `torch_native` transfers index tensors to host via `.tolist()` and is not ACLGraph-safe):
- If `dst_slots[b] < 0` or `dst_slots[b] >= num_slots`, or if `last_steps[b] < 0` or `last_steps[b] >= K_VER`, request `b` is skipped completely (including any tracking write), leaving all state pool slots unaffected.
- If `dst_slots[b]` and `last_steps[b]` are valid but `track_slots[b] < 0`, `track_slots[b] >= num_slots`, `track_steps[b] < 0`, or `track_steps[b] >= K_VER`, only the tracking checkpoint write is skipped while `dst_slots[b]` is still committed normally.

## Parameters and return value

| Parameter | Type | Shape | Dtype | Default | Description and constraints |
| --- | --- | --- | --- | --- | --- |
| `ssm_states_all` | `torch.Tensor` | `[L, num_slots, NV, 128, 128]` | `torch.bfloat16`, `torch.float32` | Required | All-layer SSM state pool updated in place. |
| `rec_k_all` | `torch.Tensor` | `[L, max_bs, K_VER, NK, 128]` | `torch.bfloat16` | Required | Normalized key records produced during verify. |
| `rec_v_all` | `torch.Tensor` | `[L, max_bs, K_VER, NV, 128]` | `torch.bfloat16` | Required | WY innovation vector records produced during verify. |
| `rec_g_all` | `torch.Tensor` | `[L, max_bs, K_VER, NV]` | `torch.float32` | Required | Cumulative log-decay records produced during verify. |
| `dst_slots` | `torch.Tensor` | `[B]` | Integer | Required | Destination slot indices in `[0, num_slots - 1]` (`< 0` or `>= num_slots` skips request). |
| `last_steps` | `torch.Tensor` | `[B]` | Integer | Required | Accepted step indices in `[0, K_VER - 1]` (`< 0` or `>= K_VER` skips request). |
| `track_slots` | `torch.Tensor` or `None` | `[B]` | Integer | `None` | Optional Radix checkpoint slot indices in `[0, num_slots - 1]` (`< 0` or `>= num_slots` skips checkpoint write). |
| `track_steps` | `torch.Tensor` or `None` | `[B]` | Integer | `None` | Optional Radix checkpoint step indices in `[0, K_VER - 1]` (`< 0` or `>= K_VER` skips checkpoint write). |
| `impl` | `str` | — | — | `"auto"` | Keyword-only; `"auto"`, `"tilelang"` (`ARCH22` and `ARCH35`), or `"torch_native"`. |

| Return value | Type | Shape | Dtype | Description and constraints |
| --- | --- | --- | --- | --- |
| `result` | `torch.Tensor` | `[L, num_slots, NV, 128, 128]` | Same as `ssm_states_all` | Original `ssm_states_all` alias updated in place. |

## tilelang backend

- **`Generation.ARCH35` (Ascend 950 / `dav-3510`)**: Requires `TileLang-Ascend` (`tile-ai/tilelang-ascend` with `tilelang/ascend/language/simd.py`), `bisheng`, `ld.lld`, and CANN 9.2+ (`c_api/asc_simd.h`). Supports `1 <= K_VER <= 16`, `1 <= GQA <= 8`, and BF16/FP32 `ssm_states_all`:
  - `1 <= K_VER <= 8`: 56-AIV flat per-V-head 2-stage software pipeline (`MTE2 || SimdVF || MTE3`) with register-cached keys, in-VF vectorized decay masking, 2-row unrolled FP32 outer-product accumulation, and streaming L2 hints (`NOTALLOC_KEEP` / `NOTALLOC_CI`).
  - `9 <= K_VER <= 16`: 28-AIC + 56-AIV triad-collaborative Cube-accelerated `MixedKernel` computing `V_dec^T @ K` (`[128, 16] @ [16, 128]`) on AIC and fusing `exp(g_last) * S_0 + dS` across both AIVs (64 rows each) with streaming L2 hints.
- **`Generation.ARCH22` (Ascend 910B / A2 / A3 / `dav-c220`)**: Requires `tilelang-mlir-ascend` (`target="npuir"`, providing `tilelang/language/customize_npuir.py`) and `bishengir-compile`. Compiles in an isolated subprocess to avoid TVM PackedFunc registry collisions with CANN TBE `libtvm.so`, then launches a cached standalone C++ extension running a single-launch persistent AIV kernel (`TILE_V=32` row tiling, hoisted per-step K/V/G loads and exponential decays, BF16/FP32 `ssm_states_all`, and optional Radix checkpoint tracking).
- Both generations perform all slot and step bounds checks on-device with zero host-device synchronization (ACLGraph-safe): non-`int32` index tensors (e.g., `torch.int64`) are bounds-checked on-device before narrowing to `int32` to prevent wrap-around aliasing, and both kernels enforce in-kernel bounds checks (`0 <= slot < num_slots`, `0 <= step < K_VER`).

## torch_native backend

- Independent FP32 PyTorch reference updating `ssm_states_all` and optional checkpoint slots in place. Uses `.tolist()` host transfers to inspect `dst_slots`, `last_steps`, `track_slots`, and `track_steps`, so it matches the invalid-slot skipping semantics but performs host-device synchronization and is not ACLGraph-safe.

## Example

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.attention.gdn import fused_gdn_commit

L, S, B, K, NK, NV, D = 4, 16, 4, 4, 16, 48, 128
ssm_all = torch.randn(L, S, NV, D, D, device="npu", dtype=torch.bfloat16) * 0.1
rec_k = torch.randn(L, B, K, NK, D, device="npu", dtype=torch.bfloat16) * 0.1
rec_v = torch.randn(L, B, K, NV, D, device="npu", dtype=torch.bfloat16) * 0.1
rec_g = -torch.cumsum(torch.rand(L, B, K, NV, device="npu", dtype=torch.float32) * 0.1, dim=2)
dst_slots = torch.arange(B, device="npu", dtype=torch.int64)
last_steps = torch.tensor([0, 1, 2, 3], device="npu", dtype=torch.int64)

fused_gdn_commit(ssm_all, rec_k, rec_v, rec_g, dst_slots, last_steps, impl="auto")
```
