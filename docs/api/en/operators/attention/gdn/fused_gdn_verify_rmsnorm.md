# fused_gdn_verify_rmsnorm

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `tilelang` | Supported | Supported |
| `torch_native` | Supported | Supported |

## Signature

The default option is `auto`, which selects `tilelang` on `Generation.ARCH35` (`TileLang-Ascend`) and `Generation.ARCH22` (`tilelang-mlir-ascend` / NPUIR) when available (`1 <= k_ver <= 16` for BF16 `ssm_states`, `1 <= k_ver <= 8` for FP32 `ssm_states`, `1 <= NV // NK <= 8`, optional `conv_bias`, optional `norm_weight`; disable via `SGL_NPU_DISABLE_TILELANG=1` or `SGL_NPU_DISABLE_FUSED_GDN_VERIFY_TILELANG=1`), falling back transparently to `torch_native`.

```python
from sgl_kernel_npu.operators.attention.gdn import fused_gdn_verify_rmsnorm


def fused_gdn_verify_rmsnorm(
    qkvz,
    ba,
    conv_weights_t,
    conv_states,
    A_log,
    dt_bias,
    ssm_states,
    cache_indices,
    norm_weight,
    *,
    batch_size,
    k_ver,
    num_k_heads,
    num_v_heads,
    head_dim=128,
    scale=None,
    eps=1e-6,
    norm_eps=1e-6,
    activation="silu",
    query_start_loc=None,
    workspace=None,
    linear_layer_idx=0,
    conv_bias=None,
    impl="auto",
): ...
```

## Description

Fuses the full speculative verification Gated DeltaNet block (`1 <= k_ver <= 16` for BF16 `ssm_states`, `1 <= k_ver <= 8` for FP32 `ssm_states`, `1 <= G = NV // NK <= 8`) into a single launch on Ascend 950 (`arch35`) and Ascend 910B/A2/A3 (`arch22`):
1. Depthwise causal Conv1D (`kernel_size=4`, optional `conv_bias`, SiLU) across `k_ver` tokens with in-place `conv_states` window shift.
2. Row-wise `Q/K` L2 normalization, cumulative log-decay (`rec_g`), and `beta = sigmoid(b)`.
3. Multi-token speculative GDN state verification against read-only BF16 or FP32 `ssm_states` (WY inverse + pipelined 28-AIC Cube GEMM on `arch35`; tiled AIV recurrence on `arch22`).
4. Optional fused gated RMSNorm output (`silu`, `swish`, `sigmoid`, or raw `[B * k_ver, NV * 128]` output when `norm_weight=None`).
5. Compact verify commit records `(rec_k, rec_v, rec_g)` written directly into `workspace` (or newly allocated tensors when `workspace is None`).

## Parameters and return value

| Parameter | Type | Shape | Dtype | Default | Description and constraints |
| --- | --- | --- | --- | --- | --- |
| `qkvz` | `torch.Tensor` | `[>= B * k_ver, (2*NK + 2*NV)*128]` (or `(2*NK+NV)*128` when `norm_weight=None`) | `torch.bfloat16` | Required | Contiguous packed `[Q \| K \| V \| Z]` (or `[Q \| K \| V]`) projection output. |
| `ba` | `torch.Tensor` | `[>= B * k_ver, 2 * NV]` | `torch.bfloat16` | Required | Contiguous packed `[b \| a]` gating projection output. |
| `conv_weights_t` | `torch.Tensor` | `[4, (2*NK + NV)*128]` | `torch.bfloat16` | Required | Contiguous transposed depthwise Conv1D weights. |
| `conv_states` | `torch.Tensor` | `[NS, k_ver + 2, (2*NK + NV)*128]` | `torch.bfloat16` | Required | Contiguous Conv1D state pool updated in place for valid slots. |
| `A_log` | `torch.Tensor` | `[NV]` | `torch.bfloat16`, `torch.float32` | Required | Contiguous per-head log-decay parameter. |
| `dt_bias` | `torch.Tensor` | `[NV]` | `torch.bfloat16`, `torch.float32` | Required | Contiguous per-head decay bias parameter. |
| `ssm_states` | `torch.Tensor` | `[NS, NV, 128, 128]` | `torch.bfloat16`, `torch.float32` | Required | Contiguous read-only SSM state pool. |
| `cache_indices` | `torch.Tensor` | `[>= B]` | `torch.int32`, `torch.int64` | Required | Active slot index per request (`< 0` skips state writes and zeroes output). |
| `norm_weight` | `torch.Tensor` or `None` | `[128]` | `torch.bfloat16`, `torch.float32` | Required | Optional contiguous RMSNorm weight vector (`None` skips gated RMSNorm). |
| `batch_size` | `int` | — | — | Required | Number of requests `B`. |
| `k_ver` | `int` | — | — | Required | Verification width (`1 <= k_ver <= 16`). |
| `num_k_heads` | `int` | — | — | Required | Number of Q/K heads (`1 <= NV // NK <= 8` for `tilelang`). |
| `num_v_heads` | `int` | — | — | Required | Number of V heads (divisible by `num_k_heads`). |
| `head_dim` | `int` | — | — | `128` | Per-head dimension (`128` only). |
| `scale` | `float` or `None` | — | — | `None` | Query scaling factor (defaults to `128 ** -0.5`). |
| `eps` | `float` | — | — | `1e-6` | Q/K L2Norm epsilon. |
| `norm_eps` | `float` | — | — | `1e-6` | RMSNorm epsilon. |
| `activation` | `str` | — | — | `"silu"` | Output gate activation: `"silu"`, `"swish"`, or `"sigmoid"`. |
| `query_start_loc` | `torch.Tensor` or `None` | `[>= B + 1]` | `torch.int32`, `torch.int64` | `None` | Optional cumulative token offsets; empty rows (`qsl[b+1] <= qsl[b]`) skip `conv_states` mutation and zero output. |
| `workspace` | `FusedGDNVerifyWorkspace` or `None` | — | — | `None` | Optional static multi-layer workspace created via `create_gdn_verify_workspace()` and populated at `linear_layer_idx`. |
| `linear_layer_idx` | `int` | — | — | `0` | Layer index into `workspace`. |
| `conv_bias` | `torch.Tensor` or `None` | `[(2*NK + NV)*128]` | `torch.bfloat16`, `torch.float32` | `None` | Optional depthwise Conv1D bias vector. |
| `impl` | `str` | — | — | `"auto"` | Keyword-only; `"auto"`, `"tilelang"` (`ARCH22` and `ARCH35`), or `"torch_native"`. |

| Return value | Type | Shape | Dtype | Description and constraints |
| --- | --- | --- | --- | --- |
| `out` | `torch.Tensor` | `[B * k_ver, NV * 128]` | `torch.bfloat16` | Contiguous gated RMSNorm verify output (`0` for padded/empty slots). |
| `rec_k` | `torch.Tensor` | `[B, k_ver, NK, 128]` | `torch.bfloat16` | Normalized key commit record. |
| `rec_v` | `torch.Tensor` | `[B, k_ver, NV, 128]` | `torch.bfloat16` | WY innovation commit record. |
| `rec_g` | `torch.Tensor` | `[B, k_ver, NV]` | `torch.float32` | Cumulative log-decay commit record. |

## Workspace helper (`create_gdn_verify_workspace`)

Use `create_gdn_verify_workspace()` to create a reusable `FusedGDNVerifyWorkspace` shared across all linear-attention layers so verify records can be committed in one `fused_gdn_commit` launch:

- **Buffer fields**:
  - `rec_k_all`: `[num_layers, max_bs, k_ver, nk, head_dim]` (`torch.bfloat16`)
  - `rec_v_all`: `[num_layers, max_bs, k_ver, nv, head_dim]` (`torch.bfloat16`)
  - `rec_g_all`: `[num_layers, max_bs, k_ver, nv]` (`torch.float32`)
- **Pre-allocation**: Call `ws.ensure_allocated(num_layers=..., min_bs=..., k_ver=..., nk=..., nv=..., head_dim=128, device=...)` to lazily allocate (or reuse when matching shape/device and `max_bs >= min_bs`, sizing `max_bs = max(min_bs, self.max_bs, 64)`).
- **ACLGraph constraint**: When a stream is currently capturing (`is_current_stream_capturing() == True`), `ensure_allocated(...)` does not allocate new memory and returns `False`. Callers must pre-allocate the workspace **before** ACLGraph capture with `min_bs` covering the maximum captured batch size and matching `(num_layers, k_ver, nk, nv, head_dim, device)`.

## tilelang backend

- **`Generation.ARCH35` (Ascend 950 / `dav-3510`)**: Requires `TileLang-Ascend` (`tile-ai/tilelang-ascend` with `tilelang/ascend/language/simd.py`), `bisheng`, `ld.lld`, and CANN 9.2+ (`c_api/asc_simd.h`). Single 28-AIC + 56-AIV `MixedKernel` with 3-stage cross-core pipelining (specialized packed fast path for `2 <= k_ver <= 4, 1 <= G <= 4, (G+1)*k_ver <= 16`, BF16 `ssm_states`, no `conv_bias`, `norm_weight != None`; generalized O(1)-UB-in-G kernel for remaining configurations), per-block exact iteration counts, register-resident `vnew`, hardware SFU division, and `NORMAL_FV` L2 store policy for `ConvState`, `Out`, `RecK`, `RecV`, and `RecG`.
- **`Generation.ARCH22` (Ascend 910B / A2 / A3 / `dav-c220`)**: Requires `tilelang-mlir-ascend` (`target="npuir"`, providing `tilelang/language/customize_npuir.py`) and `bishengir-compile`. Compiles in an isolated subprocess to avoid TVM PackedFunc registry collisions with CANN TBE `libtvm.so`, then launches a cached standalone C++ extension running a single-launch persistent AIV kernel (`TILE_V=32` row tiling, Conv1D + Q/K L2Norm + GDN verify recurrence + optional gated RMSNorm + verify record writes).
- Both generations support `1 <= k_ver <= 16` for BF16 `ssm_states` and `1 <= k_ver <= 8` for FP32 `ssm_states` (`k_ver > 8` with FP32 `ssm_states` falls back to `torch_native` under `auto`).

## torch_native backend

- Independent FP32 PyTorch reference implementation matching sequential single-token GDN decode + gated RMSNorm.

## Example

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.attention.gdn import (
    create_gdn_verify_workspace,
    fused_gdn_commit,
    fused_gdn_verify_rmsnorm,
)

L, S, B, K, NK, NV, D = 2, 16, 4, 4, 16, 48, 128
qkv_dim = (2 * NK + NV) * D
qkvz = torch.randn(B * K, qkv_dim + NV * D, device="npu", dtype=torch.bfloat16) * 0.2
ba = torch.randn(B * K, 2 * NV, device="npu", dtype=torch.bfloat16) * 0.2
conv_w = torch.randn(4, qkv_dim, device="npu", dtype=torch.bfloat16) * 0.2
conv_states = torch.randn(L, S, K + 2, qkv_dim, device="npu", dtype=torch.bfloat16) * 0.2
ssm_states_all = torch.randn(L, S, NV, D, D, device="npu", dtype=torch.bfloat16) * 0.1
A_log = torch.randn(NV, device="npu", dtype=torch.float32) * 0.5 - 1.5
dt_bias = torch.randn(NV, device="npu", dtype=torch.bfloat16) * 0.2
norm_w = torch.ones(D, device="npu", dtype=torch.bfloat16)
cache_indices = torch.arange(B, device="npu", dtype=torch.int32)

# Pre-allocate workspace outside ACLGraph capture
ws = create_gdn_verify_workspace()
assert ws.ensure_allocated(
    num_layers=L, min_bs=B, k_ver=K, nk=NK, nv=NV, head_dim=D, device=qkvz.device
)

for layer_idx in range(L):
    out, _, _, _ = fused_gdn_verify_rmsnorm(
        qkvz,
        ba,
        conv_w,
        conv_states[layer_idx],
        A_log,
        dt_bias,
        ssm_states_all[layer_idx],
        cache_indices,
        norm_w,
        batch_size=B,
        k_ver=K,
        num_k_heads=NK,
        num_v_heads=NV,
        workspace=ws,
        linear_layer_idx=layer_idx,
        impl="auto",
    )

last_steps = torch.tensor([0, 1, 2, 3], device="npu", dtype=torch.int32)
fused_gdn_commit(
    ssm_states_all, ws.rec_k_all, ws.rec_v_all, ws.rec_g_all, cache_indices, last_steps
)
```
