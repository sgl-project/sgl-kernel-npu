# minimax_h3（Ascend 950 / arch35 TileLang 融合算子套件）

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | :---: | :---: |
| `tilelang` | 不支持 | 支持 |
| `torch_native` | 支持 | 支持 |

`auto` 在 `arch35` 且 TileLang-Ascend 可用（且未设置 `SGL_NPU_DISABLE_TILELANG=1`）时自动调度至 `tilelang`，否则回退到 `torch_native`。

## 模块与可用性检查

```python
from sgl_kernel_npu.operators.diffusion import minimax_h3 as mh3

if mh3.is_minimax_h3_tilelang_available():
    ...
```

## 已注册算子列表

### DiT 融合算子（BF16 残差流 + MXFP8 量化）
- `diffusion.minimax_h3.rmsnorm_indexed_adaln_mxfp8`：RMSNorm + 索引 AdaLN + Zero-NaN ceiling-MXFP8 量化。
- `diffusion.minimax_h3.indexed_gate_rmsnorm_adaln_mxfp8`：门控残差加（与拆分层 bit-exact 的 BF16 RMS 累加）+ RMSNorm + 索引 AdaLN + ceiling-MXFP8 量化。
- `diffusion.minimax_h3.indexed_gate_add`：索引 BF16 门控残差加。
- `diffusion.minimax_h3.cv_qk_interleaved_mxfp8`：单次发射 Cube+Vector 交错 Q/K RMSNorm + 96/128 NeoX RoPE + Hadamard-128 旋转 + ceiling-MXFP8。
- `diffusion.minimax_h3.v_chunked_mxfp8`：分头 axis=0 V ceiling-MXFP8 量化（内置尾行清零）。
- `diffusion.minimax_h3.swiglu_mxfp8`：防溢出 SwiGLU（`exp` 前截断 `-gate <= 80.0`）+ ceiling-MXFP8 量化。
- `diffusion.minimax_h3.fa_chunk_to_mxfp8`：FA 分块输出融合量化并写回 `out_proj` MXFP8 缓冲。
- `diffusion.minimax_h3.adaln_unpack`：融合 AdaLN 拆包与 `(1 + scale) * norm_weight`。
- `diffusion.minimax_h3.final_norm_adaln_f32`：FinalLayer RMSNorm + 索引 AdaLN + FP32 转换。

### VideoVAE 与 AudioVAE 融合算子（FP16 / FP32）
- `diffusion.minimax_h3.vae_rmsnorm_f32_to_f16`：VideoVAE FP32 RMSNorm → FP16。
- `diffusion.minimax_h3.vae_scale_add_rmsnorm_f32_f16`：原地 FP32 缩放残差加 + FP32 RMSNorm → FP16。
- `diffusion.minimax_h3.vae_scale_add_f32_f16`：原地 FP32 缩放残差加（FP16 更新量）。
- `diffusion.minimax_h3.vae_qkv_qknorm_rope_bsnd`：打包 FP16 QKV → FP32 QK-Norm + 48/64 NeoX RoPE → 连续 `BSND` `Q, K, V`。
- `diffusion.minimax_h3.audio_upsample1d_k12_s2`：BigVGAN `UpSample1d(ratio=2, kernel_size=12)` 精确 6-tap 多相 FIR。
