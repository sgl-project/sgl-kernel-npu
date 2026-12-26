# flash_mla_sparse_prefill & fused_flash_mla_prefill

昇腾 950（arch35）基于汇聚 BF16 KV Cache 的 FlashMLA 稀疏 Prefill 算子封装。

- `flash_mla_sparse_prefill`：封装 `flash_mla.flash_mla_sparse_fwd`，返回 BF16 `[T, H, 512]`。
- `fused_flash_mla_prefill`：封装 `flash_mla.fused_norm_rope_attn_rope_cast.prefill`，融合可选 Q RMSNorm、Q RoPE、稀疏 Prefill 注意力、O 逆 RoPE 及 per-32 MXFP8 量化，返回 `(out_fp8, out_sf)`。

## 支持后端

- `auto` / `flash_mla`（ARCH35）：惰性导入昇腾 `flash_mla` 算子包。
- `torch_native`：独立 PyTorch 参考实现，用于精度校验。
