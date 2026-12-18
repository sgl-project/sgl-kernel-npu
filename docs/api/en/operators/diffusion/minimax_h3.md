# minimax_h3 (Ascend 950 / arch35 TileLang Suite)

## Hardware support

### MXFP8 DiT Operators (`rmsnorm_indexed_adaln_mxfp8`, `indexed_gate_rmsnorm_adaln_mxfp8`, `cv_qk_interleaved_mxfp8`, `v_chunked_mxfp8`, `swiglu_mxfp8`, `fa_chunk_to_mxfp8`)

| Implementation | arch22 | arch35 |
| --- | :---: | :---: |
| `tilelang` | Unsupported | Supported |
| `torch_native` | Unsupported | Supported |

### Non-MXFP8 DiT & VAE Operators (`indexed_gate_add`, `adaln_unpack`, `final_norm_adaln_f32`, `vae_rmsnorm_f32_to_f16`, `vae_scale_add_rmsnorm_f32_f16`, `vae_scale_add_f32_f16`, `vae_qkv_qknorm_rope_bsnd`, `audio_upsample1d_k12_s2`)

| Implementation | arch22 | arch35 |
| --- | :---: | :---: |
| `tilelang` | Unsupported | Supported |
| `torch_native` | Supported | Supported |

`auto` selects `tilelang` on `arch35` when TileLang-Ascend (CANN 9.2+) is importable and `SGL_NPU_DISABLE_TILELANG != 1` (falling back to `torch_native` if TileLang cannot be imported or for short attention sequences below one tile); on `arch22`, `auto` selects `torch_native` for non-MXFP8 operators and rejects MXFP8 operators with `UnsupportedGenerationError`.

## Signatures

```python
from sgl_kernel_npu.operators.diffusion import minimax_h3 as mh3

# DiT MXFP8 & BF16 residual-stream operators
def rmsnorm_indexed_adaln_mxfp8(x, shift, w_scale, indices, q_out, sc_out, eps, *, impl="auto"): ...
def indexed_gate_rmsnorm_adaln_mxfp8(res_in, update, gate, shift, w_scale, indices, res_out, q_out, sc_out, eps, *, impl="auto"): ...
def indexed_gate_add(res_in, update, gate, indices, res_out, *, impl="auto"): ...
def cv_qk_interleaved_mxfp8(qkv, qw, kw, h_rot, cos_half, sin_half, shuf_tabs, q_fp8, q_sc, k_fp8, k_sc, t_real, eps, *, chunk_h, num_heads=56, impl="auto"): ...
def v_chunked_mxfp8(qkv, v_fp8, v_sc, t_real, *, chunk_h, num_heads=56, impl="auto"): ...
def swiglu_mxfp8(x, q_out, sc_out, *, impl="auto"): ...
def fa_chunk_to_mxfp8(chunk_out, q_out, sc_out, col_off, sc_off, t_real, *, chunk_h, total_h=56, impl="auto"): ...
def adaln_unpack(raw, w12, sg_out, ws_out, *, impl="auto"): ...
def final_norm_adaln_f32(x, shift, w_scale, indices, out_f32, eps, *, impl="auto"): ...

# VideoVAE & AudioVAE operators
def vae_rmsnorm_f32_to_f16(x, w, y_out, eps, *, impl="auto"): ...
def vae_scale_add_rmsnorm_f32_f16(res, upd, scale, norm_w, res_out, y_out, eps, *, impl="auto"): ...
def vae_scale_add_f32_f16(res, upd, scale, res_out, *, impl="auto"): ...
def vae_qkv_qknorm_rope_bsnd(qkv, cos64, sin64, shuf, q_out, k_out, v_out, seq_len, eps, *, impl="auto"): ...
def audio_upsample1d_k12_s2(xp, w_eo, sh_a, sh_b, y_out, l_blk, *, bt=512, impl="auto"): ...
```

## Parameters and return value contracts

All operators write into **caller-allocated output buffers in place** and return aliases of those buffers. On the aligned `tilelang` hot path (row counts divisible by the tile size `BR` and `audio_upsample1d_k12_s2` inputs padded to `l_blk * bt + 64`), no temporary tensors are allocated; unaligned partial-tile tails, minimal-padding AudioVAE inputs (`l_blk * bt + 6 <= width < l_blk * bt + 64`), and `torch_native` fallbacks allocate temporary buffers. MXFP8 outputs (`q_out`, `q_fp8`, `k_fp8`, `v_fp8`) store `float8_e4m3fn` bytes in `uint8` (or `float8_e4m3fn`) buffers, and scale outputs (`sc_out`, `q_sc`, `k_sc`, `v_sc`) store E8M0 exponents in `uint8` buffers (1 scale per 32 elements).

### DiT Operators

| Operator | Inputs (shape, dtype) | In-place output buffers (shape, dtype) | Constraints & notes |
| --- | --- | --- | --- |
| `rmsnorm_indexed_adaln_mxfp8` | `x` `[M, H]` BF16; `shift` `[K, H]` BF16; `w_scale` `[K, H]` FP32; `indices` `[M]` int32; `eps` float | `q_out` `[M, H]` uint8; `sc_out` `[M, H//32]` uint8 | `H % 128 == 0`, arbitrary `M >= 0` (partial `M % 4` tail rows handled automatically). |
| `indexed_gate_rmsnorm_adaln_mxfp8` | `res_in`, `update` `[M, H]` BF16; `gate`, `shift` `[K, H]` BF16; `w_scale` `[K, H]` FP32; `indices` `[M]` int32; `eps` float | `res_out` `[M, H]` BF16 (may alias `res_in`); `q_out` `[M, H]` uint8; `sc_out` `[M, H//32]` uint8 | `H % 128 == 0`, arbitrary `M >= 0`. Bit-exact with `indexed_gate_add` + `rmsnorm_indexed_adaln_mxfp8`. |
| `indexed_gate_add` | `res_in`, `update` `[M, H]` BF16; `gate` `[K, H]` BF16; `indices` `[M]` int32 | `res_out` `[M, H]` BF16 (may alias `res_in`) | `H % 128 == 0`, arbitrary `M >= 0`. |
| `cv_qk_interleaved_mxfp8` | `qkv` `[T_pad, num_heads*3*128]` BF16; `qw`, `kw` `[128]` BF16; `h_rot` `[128, 128]` BF16; `cos_half`, `sin_half` `[T_pad, 64]` FP32; `shuf_tabs` `[3, 64]` uint32; `t_real` int; `eps` float; `chunk_h` (`8` or `14`) | `q_fp8`, `k_fp8` `[C, t_real, chunk_h*128]` uint8; `q_sc`, `k_sc` `[C, t_real, chunk_h*4]` uint8 (`C = num_heads // chunk_h`) | Explicit `impl="tilelang"` requires `t_real >= 32` (`chunk_h=8`) or `t_real >= 16` (`chunk_h=14`); `impl="auto"` routes shorter `0 < t_real < BT` to `torch_native`. |
| `v_chunked_mxfp8` | `qkv` `[T_pad, num_heads*3, 128]` BF16; `t_real` int; `chunk_h` int | `v_fp8` `[C, T_pad, chunk_h, 128]` uint8; `v_sc` `[C, T_blk64, chunk_h, 128, 2]` uint8 (`T_blk64 = ceil(t_real/64)`, `T_pad = 64 * T_blk64`) | Requires `T_pad = 64 * ceil(t_real / 64)`; zeroes padded tail rows `[t_real : T_pad]` inside the kernel. |
| `swiglu_mxfp8` | `x` `[M, 2*H_half]` BF16 | `q_out` `[M, H_half]` uint8; `sc_out` `[M, H_half//32]` uint8 | `H_half % 2048 == 0`, arbitrary `M >= 0` (partial `M % 8` tail rows handled automatically). Clamps `-gate <= 80.0` before `exp`. |
| `fa_chunk_to_mxfp8` | `chunk_out` `[t_real, chunk_h*128]` BF16; `col_off`, `sc_off`, `t_real`, `chunk_h`, `total_h=56` | `q_out` `[T_pad, total_h*128]` uint8 (writes `[:t_real, col_off:col_off+chunk_h*128]`); `sc_out` `[T_pad, total_h*4]` uint8 | Explicit `impl="tilelang"` requires `t_real >= 32` (`chunk_h=8`) or `t_real >= 16` (`chunk_h=14`); `impl="auto"` routes shorter sequences to `torch_native`. |
| `adaln_unpack` | `raw` `[K, 6, H]` BF16; `w12` `[2, H]` FP32 | `sg_out` `[4, K, H]` BF16; `ws_out` `[2, K, H]` FP32 | `H % 128 == 0`. |
| `final_norm_adaln_f32` | `x` `[M, H]` BF16; `shift` `[K, H]` BF16; `w_scale` `[K, H]` FP32; `indices` `[M]` int32; `eps` float | `out_f32` `[M, H]` FP32 | `H % 128 == 0`, arbitrary `M >= 0` (partial `M % 2` tail rows handled automatically). |

### VideoVAE & AudioVAE Operators and Table Builders

| Operator / Helper | Inputs (shape, dtype) | In-place output buffers / Return (shape, dtype) | Constraints & notes |
| --- | --- | --- | --- |
| `vae_rmsnorm_f32_to_f16` | `x` `[M, H]` FP32; `w` `[H]` FP32; `eps` float | `y_out` `[M, H]` FP16 | `H % 128 == 0`, arbitrary `M >= 0`. |
| `vae_scale_add_rmsnorm_f32_f16` | `res` `[M, H]` FP32; `upd` `[M, H]` FP16; `scale`, `norm_w` `[H]` FP32; `eps` float | `res_out` `[M, H]` FP32 (may alias `res`); `y_out` `[M, H]` FP16 | `H % 128 == 0`, arbitrary `M >= 0`. |
| `vae_scale_add_f32_f16` | `res` `[M, H]` FP32; `upd` `[M, H]` FP16; `scale` `[H]` FP32 | `res_out` `[M, H]` FP32 (may alias `res`) | `H % 128 == 0`, arbitrary `M >= 0`. |
| `vae_qkv_qknorm_rope_bsnd` | `qkv` `[M, heads, 3*64]` FP16; `cos64`, `sin64` `[seq_len, 64]` FP32; `shuf` `[64]` uint32; `seq_len` int; `eps` float | `q_out`, `k_out`, `v_out` `[M, heads, 64]` FP16 | Indexes shared RoPE table by `row % seq_len`. |
| `build_vae_cos_sin_64` | `cos`, `sin` `[1, S, 1, 48]`, shared `[B, S, 1, 48]`, `[S, 1, 48]`, or `[S, 48]` | Returns `(cos64, sin64)` `[S, 64]` FP32 | Requires a shared RoPE table across the batch; raises `ValueError` if batch entries differ. |
| `audio_upsample1d_k12_s2` | `xp` `[N, W_in]` FP32; `w_eo` `[16]` FP32; `sh_a`, `sh_b` `[6, 64]` uint32; `l_blk` int; `bt=512` | `y_out` `[N, W_out]` FP32 | Requires `bt > 0`, `bt % 64 == 0`, `W_in >= l_blk * bt + 6`, and `W_out >= 2 * l_blk * bt`. Supplying `W_in >= l_blk * bt + 64` avoids an internal right-pad copy in the TileLang backend. |

## tilelang

Available on Ascend 950 (`arch35`) with TileLang-Ascend and CANN 9.2+ (`asc_simd.h`, `bisheng`, `ld.lld`). Uses DaVinci v5 `T.SimdVF` and Cube+Vector `MixedKernel` pipelines with Zero-NaN ceiling-scale MXFP8 quantization (`|x * inv_scale| <= 448.0`). All kernels are dynamically tiled and cached per geometry.

## torch_native

Independent PyTorch reference implementation for accuracy comparison and non-TileLang fallback. MXFP8 operators require `arch35` because `aclnnCast` to `torch.float8_e4m3fn` is unsupported on `arch22`.

## Example

```python
import torch
import torch_npu  # noqa: F401
from sgl_kernel_npu.operators.diffusion import minimax_h3 as mh3

dev = torch.device("npu")

# 1. DiT RMSNorm + indexed AdaLN + MXFP8 (arch35)
m, hidden = 64, 5376
x = torch.randn(m, hidden, device=dev, dtype=torch.bfloat16)
shift = torch.randn(2, hidden, device=dev, dtype=torch.bfloat16)
w_scale = torch.ones(2, hidden, device=dev, dtype=torch.float32)
indices = torch.zeros(m, device=dev, dtype=torch.int32)
q_out = torch.empty(m, hidden, device=dev, dtype=torch.uint8)
sc_out = torch.empty(m, hidden // 32, device=dev, dtype=torch.uint8)
mh3.rmsnorm_indexed_adaln_mxfp8(x, shift, w_scale, indices, q_out, sc_out, 1e-6)

# 2. VideoVAE FP32 RMSNorm -> FP16 (arch22 / arch35)
res = torch.randn(16, 2048, device=dev, dtype=torch.float32)
nw = torch.ones(2048, device=dev, dtype=torch.float32)
y = torch.empty(16, 2048, device=dev, dtype=torch.float16)
mh3.vae_rmsnorm_f32_to_f16(res, nw, y, 1e-5)
```
