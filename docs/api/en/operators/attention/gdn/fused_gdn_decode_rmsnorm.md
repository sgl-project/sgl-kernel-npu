# fused_gdn_decode_rmsnorm

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `tilelang` | Supported | Supported |
| `torch_native` | Supported | Supported |

## Signature

The default option is `auto`, which selects `tilelang` on `Generation.ARCH35` (`TileLang-Ascend`) and `Generation.ARCH22` (`tilelang-mlir-ascend` / NPUIR) when available (unless disabled via `SGL_NPU_DISABLE_TILELANG=1`, `SGL_NPU_DISABLE_FUSED_GDN_DECODE=1`, or `SGL_NPU_DISABLE_FUSED_GDN_DECODE_TILELANG=1`) and falls back transparently to `torch_native`.

```python
from sgl_kernel_npu.operators.attention.gdn import fused_gdn_decode_rmsnorm


def fused_gdn_decode_rmsnorm(
    projected_states_qkvz,
    projected_states_ba,
    conv_weights_t,
    conv_state,
    ssm_state,
    cache_indices,
    A_log,
    dt_bias,
    norm_weight,
    num_k_heads,
    num_v_heads,
    scale=None,
    norm_eps=1e-6,
    activation="silu",
    conv_bias=None,
    *,
    impl="auto",
): ...
```

## Description

Fuses single-token Gated DeltaNet decode on Ascend 950 (`arch35`) and Ascend 910B/A2/A3 (`arch22`) into a single persistent AIV kernel:
1. Depthwise causal Conv1D (`kernel_size=4`, optional `conv_bias`, SiLU) with in-place 3-DMA `conv_state` window shift (`win_len >= 3`).
2. Row-wise `Q/K` L2 normalization (with `scale`) and GDN gating (`decay`, `beta`).
3. Recurrent Gated Delta Rule state update in place on BF16 or FP32 `ssm_state` (`[NS, NV, 128, 128]`).
4. Optional fused gated RMSNorm output (`norm_weight != None`): `RMSNorm(o, norm_weight, norm_eps) * gate(z)` (`silu`, `swish`, or `sigmoid`), or raw `[B, NV * 128]` output when `norm_weight=None`.

Padded rows (`cache_indices[b] < 0`) leave `conv_state` and `ssm_state` untouched and deterministically write zeros to `out[b]`.

## Parameters and return value

| Parameter | Type | Shape | Dtype | Default | Description and constraints |
| --- | --- | --- | --- | --- | --- |
| `projected_states_qkvz` | `torch.Tensor` | `[B, (2*NK + 2*NV)*128]` (or `[(2*NK+NV)*128]` when `norm_weight=None`) | `torch.bfloat16` | Required | Contiguous packed `[Q \| K \| V \| Z]` (or `[Q \| K \| V]`) projection output. |
| `projected_states_ba` | `torch.Tensor` | `[B, 2*NV]` | `torch.bfloat16` | Required | Contiguous packed `[b \| a]` gating projection output. |
| `conv_weights_t` | `torch.Tensor` | `[4, (2*NK + NV)*128]` | `torch.bfloat16` | Required | Contiguous transposed depthwise Conv1D weights. |
| `conv_state` | `torch.Tensor` | `[NS, >=3, (2*NK + NV)*128]` | `torch.bfloat16` | Required | Contiguous Conv1D state pool updated in place (operates on trailing 3 rows). |
| `ssm_state` | `torch.Tensor` | `[NS, NV, 128, 128]` | `torch.bfloat16`, `torch.float32` | Required | Contiguous recurrent SSM state pool updated in place. |
| `cache_indices` | `torch.Tensor` | `[B]` | `torch.int32`, `torch.int64` | Required | Active slot index per request (`< 0` skips state update and zeroes output). |
| `A_log` | `torch.Tensor` | `[NV]` | `torch.bfloat16`, `torch.float32` | Required | Contiguous per-head log-decay parameter. |
| `dt_bias` | `torch.Tensor` | `[NV]` | `torch.bfloat16`, `torch.float32` | Required | Contiguous per-head decay bias parameter. |
| `norm_weight` | `torch.Tensor` or `None` | `[128]` | `torch.bfloat16`, `torch.float32` | Required (accepts `None`) | Contiguous RMSNorm weight vector; pass `None` to skip gated RMSNorm and return raw `[B, NV * 128]` values (allowing `[B, (2*NK + NV)*128]` or `[B, (2*NK + 2*NV)*128]` input). |
| `num_k_heads` | `int` | — | — | Required | Number of Q/K heads (`1 <= NV // NK <= 8`). |
| `num_v_heads` | `int` | — | — | Required | Number of V heads (divisible by `num_k_heads`). |
| `scale` | `float` or `None` | — | — | `None` | Query scaling factor (defaults to `128 ** -0.5`). |
| `norm_eps` | `float` | — | — | `1e-6` | RMSNorm epsilon. |
| `activation` | `str` | — | — | `"silu"` | Output gate activation: `"silu"`, `"swish"`, or `"sigmoid"`. |
| `conv_bias` | `torch.Tensor` or `None` | `[(2*NK + NV)*128]` | `torch.bfloat16`, `torch.float32` | `None` | Optional depthwise Conv1D bias vector. |
| `impl` | `str` | — | — | `"auto"` | Keyword-only; `"auto"`, `"tilelang"` (`ARCH22` and `ARCH35`), or `"torch_native"`. |

| Return value | Type | Shape | Dtype | Description and constraints |
| --- | --- | --- | --- | --- |
| `out` | `torch.Tensor` | `[B, NV * 128]` | `torch.bfloat16` | Contiguous gated RMSNorm output (`0` for padded slots). |

## tilelang backend

- **`Generation.ARCH35` (Ascend 950 / `dav-3510`)**: Requires `TileLang-Ascend` (`tile-ai/tilelang-ascend` with `tilelang/ascend/language/simd.py`), `bisheng`, `ld.lld`, and CANN 9.2+ (`c_api/asc_simd.h`). Launches 56 AIVs with a continuous 2-stage software pipeline across all `(iters * G)` heads, alias-free `SSMState_in`/`SSMState_out` streaming (`NOTALLOC_KEEP`/`NOTALLOC_CI`), `NORMAL_FV` L2 stores for `ConvState` and `Out`, hardware SFU division, and 2-row algebraic latency hiding inside `SimdVF`.
- **`Generation.ARCH22` (Ascend 910B / A2 / A3 / `dav-c220`)**: Requires `tilelang-mlir-ascend` (`target="npuir"`, providing `tilelang/language/customize_npuir.py`) and `bishengir-compile`. Compiles in an isolated subprocess to avoid TVM PackedFunc registry collisions with CANN TBE `libtvm.so`, then launches a cached standalone C++ extension running a single-launch persistent AIV kernel (`TILE_V=32` row tiling, in-place Conv1D window shift, Q/K L2Norm, GDN gating, BF16/FP32 SSM update, and optional gated RMSNorm).

## torch_native backend

- Independent FP32 PyTorch reference implementation updating `conv_state` and `ssm_state` in place.
