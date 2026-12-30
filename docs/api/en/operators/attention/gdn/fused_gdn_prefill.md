# fused_gdn_prefill

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `tilelang` | Supported | Supported |
| `torch_native` | Supported | Supported |

## Signature

The default option is `auto`, which selects `tilelang` on `Generation.ARCH35` (`TileLang-Ascend`) and `Generation.ARCH22` (`tilelang-mlir-ascend` / NPUIR) when available (unless disabled via `SGL_NPU_DISABLE_TILELANG=1` or `SGL_NPU_DISABLE_FUSED_GDN_PREFILL_TILELANG=1`), falling back transparently to `torch_native`.

```python
from sgl_kernel_npu.operators.attention.gdn import (
    build_gdn_prefill_chunk_meta,
    can_run_fused_gdn_prefill,
    fused_gdn_prefill,
)

def fused_gdn_prefill(
    mixed_qkv,
    a,
    b,
    A_log,
    dt_bias,
    ssm_states,
    cache_indices,
    cu_seqlens,
    chunk_indices,
    chunk_offsets,
    num_k_heads,
    num_v_heads,
    total_valid_tokens=None,
    ckpt_chunk_idx=None,
    ckpt_dst_slots=None,
    norm_weight=None,
    norm_eps=1e-6,
    activation="silu",
    z_source=None,
    z_offset=0,
    *,
    impl="auto",
):
    ...
```

## Description

Executes the full Gated Delta Net (GDN) prefill pipeline on Ascend 950 (`arch35`) and Ascend 910B/A2/A3 (`arch22`) without copying `V` out of `mixed_qkv`, supporting variable-length packed sequences (`cu_seqlens`), BF16/FP32 `ssm_states`, optional Radix Cache checkpointing (`ckpt_chunk_idx`/`ckpt_dst_slots`), and optional in-kernel fused Gated RMSNorm (`norm_weight`, `silu`/`swish`/`sigmoid` reading `z` from `z_source` at `z_offset`).

- On **`arch35`**, the `tilelang` backend eliminates intermediate `W`/`U`/`ATTN`/`GCUM` HBM buffers via a 2-kernel chunked pipeline (Stage 0 56-AIV L2Norm + Gating + `vscatter` transpose, followed by Fused Stage 1+2 28-AIC / 56-AIV Algebraic WY Fusion keeping $H \in \mathbb{R}^{128 \times 128}$ on-chip across chunks).
- On **`arch22`**, the `tilelang` backend runs a single-launch persistent NPUIR AIV kernel (`TILE_V=32` row tiling) fusing Q/K L2Norm, GDN gating, recurrent state update, optional Radix Cache checkpointing, and optional Gated RMSNorm.

## Parameters and return value

| Parameter | Type | Shape | Dtype | Default | Description and constraints |
| --- | --- | --- | --- | --- | --- |
| `mixed_qkv` | `torch.Tensor` | `[T, (2*NK + NV)*128]` | `torch.bfloat16` | Required | Contiguous packed QKV tensor on NPU. |
| `a` | `torch.Tensor` | `[T, NV]` | `torch.bfloat16`, `torch.float32` | Required | Contiguous pre-softplus decay projection. |
| `b` | `torch.Tensor` | `[T, NV]` | `torch.bfloat16`, `torch.float32` | Required | Contiguous pre-sigmoid beta projection. |
| `A_log` | `torch.Tensor` | `[NV]` | `torch.bfloat16`, `torch.float32` | Required | Per-head log-decay scale parameter. |
| `dt_bias` | `torch.Tensor` | `[NV]` | `torch.bfloat16`, `torch.float32` | Required | Per-head decay bias parameter. |
| `ssm_states` | `torch.Tensor` | `[num_slots, NV, 128, 128]` | `torch.bfloat16`, `torch.float32` | Required | Contiguous writable SSM state pool updated in place. |
| `cache_indices` | `torch.Tensor` | `[B]` | `torch.int32` | Required | Active state slot index per sequence (`< 0` skips state read/write). |
| `cu_seqlens` | `torch.Tensor` | `[B + 1]` | `torch.int32` | Required | Cumulative sequence lengths (`cu_seqlens[0] == 0`; supports empty sequences). |
| `chunk_indices` | `torch.Tensor` | `[NT, 2]` | `torch.int32` | Required | `(seq_id, chunk_id)` mapping from `build_gdn_prefill_chunk_meta`. |
| `chunk_offsets` | `torch.Tensor` | `[B + 1]` | `torch.int32` | Required | Cumulative chunk offsets from `build_gdn_prefill_chunk_meta`. |
| `num_k_heads` | `int` | — | — | Required | Number of Q/K heads (any positive integer dividing `num_v_heads`). |
| `num_v_heads` | `int` | — | — | Required | Number of V heads. |
| `total_valid_tokens` | `int` or `None` | — | — | `None` | Valid token count; trailing padded rows `[total_valid_tokens:]` are zeroed. |
| `ckpt_chunk_idx` | `torch.Tensor` or `None` | `[B]` | `torch.int32` | `None` | Optional chunk index at which to snapshot entering state `H`. |
| `ckpt_dst_slots` | `torch.Tensor` or `None` | `[B]` | `torch.int32` | `None` | Destination slots in `ssm_states` for checkpoints (`< 0` skips). |
| `norm_weight` | `torch.Tensor` or `None` | `[128]` | `torch.bfloat16`, `torch.float32` | `None` | Optional RMSNorm weight vector enabling fused Gated RMSNorm (`tilelang`/`torch_native`). |
| `norm_eps` | `float` | — | — | `1e-6` | RMSNorm epsilon when `norm_weight` is provided. |
| `activation` | `str` | — | — | `"silu"` | Gate activation when `norm_weight` is provided: `"silu"`, `"swish"`, or `"sigmoid"`. |
| `z_source` | `torch.Tensor` or `None` | `[>= T, >= z_offset + NV*128]` | `torch.bfloat16` | `None` | Optional source tensor holding packed gate `Z` (defaults to `mixed_qkv` at offset `(2*NK+NV)*128`). |
| `z_offset` | `int` | — | — | `0` | Column offset of `Z` inside `z_source`. |
| `impl` | `str` | — | — | `"auto"` | Keyword-only; `"auto"`, `"tilelang"` (`ARCH22` and `ARCH35`), or `"torch_native"`. |

| Return value | Type | Shape | Dtype | Description and constraints |
| --- | --- | --- | --- | --- |
| `output` | `torch.Tensor` | `[T, NV, 128]` | `torch.bfloat16` | Newly allocated prefill attention (or fused gated RMSNorm) output on the same NPU device. |

## tilelang backend

- **`Generation.ARCH35` (Ascend 950 / `dav-3510`)**: Requires `TileLang-Ascend` (`tile-ai/tilelang-ascend` with `tilelang/ascend/language/simd.py`), `bisheng`, `ld.lld`, and CANN 9.2+ (`c_api/asc_simd.h`). Pure-TileLang 2-kernel chunked pipeline (zero Triton dependency, zero intermediate `W`/`U`/`ATTN`/`GCUM` HBM) with double-buffered `T.Stage(0/1)` prefetch, 8-row panel-blocked 32×32 triangular solve, direct `S.vsstb` compact-NZ packing, arbitrary `nk` (`nv % nk == 0`, including non-power-of-two `nk`), BF16/FP32 `ssm_states`, Radix Cache checkpointing, and optional fused Gated RMSNorm (`silu`/`swish`/`sigmoid`).
- **`Generation.ARCH22` (Ascend 910B / A2 / A3 / `dav-c220`)**: Requires `tilelang-mlir-ascend` (`target="npuir"`, providing `tilelang/language/customize_npuir.py`) and `bishengir-compile`. Compiles in an isolated subprocess to avoid TVM PackedFunc registry collisions with CANN TBE `libtvm.so`, then launches a cached standalone C++ extension running a single-launch persistent AIV kernel (`TILE_V=32` row tiling) supporting arbitrary `nk` (`nv % nk == 0`), BF16/FP32 `ssm_states`, Radix Cache checkpointing, and optional fused Gated RMSNorm.

## torch_native backend

- Independent FP32 PyTorch step-by-step recurrent implementation updating `ssm_states` and optional checkpoints in place.

## Example

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.attention.gdn import (
    build_gdn_prefill_chunk_meta,
    fused_gdn_prefill,
)

nk, nv, d = 16, 48, 128
seq_lens = [129, 64]
T = sum(seq_lens)
mixed_qkv = torch.randn(T, (2 * nk + nv) * d, device="npu", dtype=torch.bfloat16)
a = torch.randn(T, nv, device="npu", dtype=torch.bfloat16)
b = torch.randn(T, nv, device="npu", dtype=torch.bfloat16)
A_log = torch.randn(nv, device="npu", dtype=torch.float32) * 0.2 - 1.0
dt_bias = torch.randn(nv, device="npu", dtype=torch.bfloat16) * 0.1
ssm_states = torch.zeros(4, nv, d, d, device="npu", dtype=torch.bfloat16)
cache_indices = torch.tensor([0, 1], device="npu", dtype=torch.int32)
cu_seqlens = torch.tensor([0, 129, 193], device="npu", dtype=torch.int32)
cidx, coff, _, total_valid = build_gdn_prefill_chunk_meta(seq_lens, mixed_qkv.device)

out = fused_gdn_prefill(
    mixed_qkv, a, b, A_log, dt_bias, ssm_states, cache_indices, cu_seqlens,
    cidx, coff, nk, nv, total_valid_tokens=total_valid, impl="auto",
)
```
