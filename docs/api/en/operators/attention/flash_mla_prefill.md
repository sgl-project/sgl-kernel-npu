# flash_mla_sparse_prefill & fused_flash_mla_prefill

Ascend 950 (arch35) FlashMLA sparse prefill operators over gathered BF16 KV caches.

- `flash_mla_sparse_prefill`: wraps `flash_mla.flash_mla_sparse_fwd` and returns BF16 `[T, H, 512]`.
- `fused_flash_mla_prefill`: wraps `flash_mla.fused_norm_rope_attn_rope_cast.prefill`, fusing optional Q RMSNorm, Q RoPE, sparse prefill attention, inverse O RoPE, and per-32 MXFP8 quantization into `(out_fp8, out_sf)`.

## Backends

- `auto` / `flash_mla` (ARCH35): lazily imports the Ascend `flash_mla` wheel.
- `torch_native`: independent CPU PyTorch reference for numerical validation.
