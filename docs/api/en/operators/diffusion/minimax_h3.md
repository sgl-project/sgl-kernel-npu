# minimax_h3 (Ascend 950 / arch35 TileLang Suite)

## Hardware support

| Implementation | arch22 | arch35 |
| --- | :---: | :---: |
| `tilelang` | Unsupported | Supported |
| `torch_native` | Supported | Supported |

`auto` dispatches to `tilelang` on `arch35` when TileLang-Ascend is available (`SGL_NPU_DISABLE_TILELANG != 1`), and falls back to `torch_native` otherwise.

## Module & Availability

```python
from sgl_kernel_npu.operators.diffusion import minimax_h3 as mh3

if mh3.is_minimax_h3_tilelang_available():
    ...
```

## Registered Operators

### DiT Operators (MXFP8 + BF16 Residual Stream)
- `diffusion.minimax_h3.rmsnorm_indexed_adaln_mxfp8`: RMSNorm + indexed AdaLN + Zero-NaN ceiling-MXFP8 quantization.
- `diffusion.minimax_h3.indexed_gate_rmsnorm_adaln_mxfp8`: Gated residual add (BF16-exact RMS accumulation) + RMSNorm + indexed AdaLN + ceiling-MXFP8 quantization.
- `diffusion.minimax_h3.indexed_gate_add`: Indexed BF16 gated residual add.
- `diffusion.minimax_h3.cv_qk_interleaved_mxfp8`: Single-launch Cube+Vector interleaved Q/K RMSNorm + 96/128 NeoX RoPE + Hadamard-128 rotation + ceiling-MXFP8.
- `diffusion.minimax_h3.v_chunked_mxfp8`: Head-chunked axis=0 V ceiling-MXFP8 with built-in tail-row zeroing.
- `diffusion.minimax_h3.swiglu_mxfp8`: Overflow-safe SwiGLU (`min(-gate, 80.0)` before `exp`) + ceiling-MXFP8.
- `diffusion.minimax_h3.fa_chunk_to_mxfp8`: FA chunk output -> `out_proj` ceiling-MXFP8 scatter.
- `diffusion.minimax_h3.adaln_unpack`: Fused AdaLN unpack and `(1 + scale) * norm_weight`.
- `diffusion.minimax_h3.final_norm_adaln_f32`: FinalLayer RMSNorm + indexed AdaLN + FP32 cast.

### VideoVAE & AudioVAE Operators (FP16 / FP32)
- `diffusion.minimax_h3.vae_rmsnorm_f32_to_f16`: VideoVAE FP32 RMSNorm -> FP16.
- `diffusion.minimax_h3.vae_scale_add_rmsnorm_f32_f16`: In-place FP32 scaled residual add + FP32 RMSNorm -> FP16.
- `diffusion.minimax_h3.vae_scale_add_f32_f16`: In-place FP32 scaled residual add with FP16 update.
- `diffusion.minimax_h3.vae_qkv_qknorm_rope_bsnd`: Packed FP16 QKV -> FP32 QK-Norm + 48/64 NeoX RoPE -> contiguous `BSND` `Q, K, V`.
- `diffusion.minimax_h3.audio_upsample1d_k12_s2`: Exact 6-tap polyphase FIR for BigVGAN `UpSample1d(ratio=2, kernel_size=12)`.
