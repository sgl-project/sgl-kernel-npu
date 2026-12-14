# minimax_h3（Ascend 950 / arch35 TileLang 融合算子套件）

## 硬件支持

### MXFP8 DiT 算子（`rmsnorm_indexed_adaln_mxfp8`、`indexed_gate_rmsnorm_adaln_mxfp8`、`cv_qk_interleaved_mxfp8`、`v_chunked_mxfp8`、`swiglu_mxfp8`、`fa_chunk_to_mxfp8`）

| 实现 | arch22 | arch35 |
| --- | :---: | :---: |
| `tilelang` | 不支持 | 支持 |
| `torch_native` | 不支持 | 支持 |

### 非 MXFP8 DiT 与 VAE 算子（`indexed_gate_add`、`adaln_unpack`、`final_norm_adaln_f32`、`vae_rmsnorm_f32_to_f16`、`vae_scale_add_rmsnorm_f32_f16`、`vae_scale_add_f32_f16`、`vae_qkv_qknorm_rope_bsnd`、`audio_upsample1d_k12_s2`）

| 实现 | arch22 | arch35 |
| --- | :---: | :---: |
| `tilelang` | 不支持 | 支持 |
| `torch_native` | 支持 | 支持 |

`auto` 在 `arch35` 且 TileLang-Ascend（CANN 9.2+）可导入且未设置 `SGL_NPU_DISABLE_TILELANG=1` 时自动调度至 `tilelang`（若导入失败或短序列小于单个 attention tile 则自动回退至 `torch_native`）；在 `arch22` 上非 MXFP8 算子自动调度至 `torch_native`，MXFP8 算子抛出 `UnsupportedGenerationError`。

## 接口签名

```python
from sgl_kernel_npu.operators.diffusion import minimax_h3 as mh3

# DiT MXFP8 与 BF16 残差流算子
def rmsnorm_indexed_adaln_mxfp8(x, shift, w_scale, indices, q_out, sc_out, eps, *, impl="auto"): ...
def indexed_gate_rmsnorm_adaln_mxfp8(res_in, update, gate, shift, w_scale, indices, res_out, q_out, sc_out, eps, *, impl="auto"): ...
def indexed_gate_add(res_in, update, gate, indices, res_out, *, impl="auto"): ...
def cv_qk_interleaved_mxfp8(qkv, qw, kw, h_rot, cos_half, sin_half, shuf_tabs, q_fp8, q_sc, k_fp8, k_sc, t_real, eps, *, chunk_h, num_heads=56, impl="auto"): ...
def v_chunked_mxfp8(qkv, v_fp8, v_sc, t_real, *, chunk_h, num_heads=56, impl="auto"): ...
def swiglu_mxfp8(x, q_out, sc_out, *, impl="auto"): ...
def fa_chunk_to_mxfp8(chunk_out, q_out, sc_out, col_off, sc_off, t_real, *, chunk_h, total_h=56, impl="auto"): ...
def adaln_unpack(raw, w12, sg_out, ws_out, *, impl="auto"): ...
def final_norm_adaln_f32(x, shift, w_scale, indices, out_f32, eps, *, impl="auto"): ...

# VideoVAE 与 AudioVAE 算子
def vae_rmsnorm_f32_to_f16(x, w, y_out, eps, *, impl="auto"): ...
def vae_scale_add_rmsnorm_f32_f16(res, upd, scale, norm_w, res_out, y_out, eps, *, impl="auto"): ...
def vae_scale_add_f32_f16(res, upd, scale, res_out, *, impl="auto"): ...
def vae_qkv_qknorm_rope_bsnd(qkv, cos64, sin64, shuf, q_out, k_out, v_out, seq_len, eps, *, impl="auto"): ...
def audio_upsample1d_k12_s2(xp, w_eo, sh_a, sh_b, y_out, l_blk, *, bt=512, impl="auto"): ...
```

## 参数与返回值约定

所有算子均**原地写入调用方预分配的输出缓冲区**并返回对应张量别名。在对齐的 `tilelang` 热路径（行数整除 tile 大小 `BR`，且 `audio_upsample1d_k12_s2` 输入长度已填充至 `l_blk * bt + 64`）上无隐式临时分配；非对齐尾行、最小填充的 AudioVAE 输入（`l_blk * bt + 6 <= width < l_blk * bt + 64`）以及 `torch_native` 回退路径会分配临时缓冲。MXFP8 数据输出（`q_out`、`q_fp8`、`k_fp8`、`v_fp8`）以 `uint8`（或 `float8_e4m3fn`）存储 `float8_e4m3fn` 原始字节，缩放因子输出（`sc_out`、`q_sc`、`k_sc`、`v_sc`）以 `uint8` 存储 E8M0 指数（每 32 个元素 1 个缩放因子）。

### DiT 算子

| 算子 | 输入（shape / dtype） | 原地输出缓冲（shape / dtype） | 约束与说明 |
| --- | --- | --- | --- |
| `rmsnorm_indexed_adaln_mxfp8` | `x` `[M, H]` BF16；`shift` `[K, H]` BF16；`w_scale` `[K, H]` FP32；`indices` `[M]` int32；`eps` float | `q_out` `[M, H]` uint8；`sc_out` `[M, H//32]` uint8 | `H % 128 == 0`，支持任意 `M >= 0`（自动处理 `M % 4` 尾行）。 |
| `indexed_gate_rmsnorm_adaln_mxfp8` | `res_in`、`update` `[M, H]` BF16；`gate`、`shift` `[K, H]` BF16；`w_scale` `[K, H]` FP32；`indices` `[M]` int32；`eps` float | `res_out` `[M, H]` BF16（可与 `res_in` 复用）；`q_out` `[M, H]` uint8；`sc_out` `[M, H//32]` uint8 | `H % 128 == 0`，支持任意 `M >= 0`，与拆分层 `indexed_gate_add` + `rmsnorm_indexed_adaln_mxfp8` bit-exact。 |
| `indexed_gate_add` | `res_in`、`update` `[M, H]` BF16；`gate` `[K, H]` BF16；`indices` `[M]` int32 | `res_out` `[M, H]` BF16（可与 `res_in` 复用） | `H % 128 == 0`，支持任意 `M >= 0`。 |
| `cv_qk_interleaved_mxfp8` | `qkv` `[T_pad, num_heads*3*128]` BF16；`qw`、`kw` `[128]` BF16；`h_rot` `[128, 128]` BF16；`cos_half`、`sin_half` `[T_pad, 64]` FP32；`shuf_tabs` `[3, 64]` uint32；`t_real` int；`eps` float；`chunk_h`（`8` 或 `14`） | `q_fp8`、`k_fp8` `[C, t_real, chunk_h*128]` uint8；`q_sc`、`k_sc` `[C, t_real, chunk_h*4]` uint8（`C = num_heads // chunk_h`） | 显式 `impl="tilelang"` 要求 `t_real >= 32`（`chunk_h=8`）或 `t_real >= 16`（`chunk_h=14`）；`impl="auto"` 对更短序列自动回退 `torch_native`。 |
| `v_chunked_mxfp8` | `qkv` `[T_pad, num_heads*3, 128]` BF16；`t_real` int；`chunk_h` int | `v_fp8` `[C, T_pad, chunk_h, 128]` uint8；`v_sc` `[C, T_blk64, chunk_h, 128, 2]` uint8（`T_blk64 = ceil(t_real/64)`，`T_pad = 64 * T_blk64`） | 要求 `T_pad = 64 * ceil(t_real / 64)`，核内自动清零 `[t_real : T_pad]` 尾行。 |
| `swiglu_mxfp8` | `x` `[M, 2*H_half]` BF16 | `q_out` `[M, H_half]` uint8；`sc_out` `[M, H_half//32]` uint8 | `H_half % 2048 == 0`，支持任意 `M >= 0`（自动处理 `M % 8` 尾行），`exp` 前截断 `-gate <= 80.0`。 |
| `fa_chunk_to_mxfp8` | `chunk_out` `[t_real, chunk_h*128]` BF16；`col_off`、`sc_off`、`t_real`、`chunk_h`、`total_h=56` | `q_out` `[T_pad, total_h*128]` uint8（写 `[:t_real, col_off:col_off+chunk_h*128]`）；`sc_out` `[T_pad, total_h*4]` uint8 | 显式 `impl="tilelang"` 要求 `t_real >= 32`（`chunk_h=8`）或 `t_real >= 16`（`chunk_h=14`）；`impl="auto"` 对更短序列自动回退 `torch_native`。 |
| `adaln_unpack` | `raw` `[K, 6, H]` BF16；`w12` `[2, H]` FP32 | `sg_out` `[4, K, H]` BF16；`ws_out` `[2, K, H]` FP32 | `H % 128 == 0`。 |
| `final_norm_adaln_f32` | `x` `[M, H]` BF16；`shift` `[K, H]` BF16；`w_scale` `[K, H]` FP32；`indices` `[M]` int32；`eps` float | `out_f32` `[M, H]` FP32 | `H % 128 == 0`，支持任意 `M >= 0`（自动处理 `M % 2` 尾行）。 |

### VideoVAE / AudioVAE 算子与查表构造工具

| 算子 / 辅助函数 | 输入（shape / dtype） | 原地输出缓冲 / 返回值（shape / dtype） | 约束与说明 |
| --- | --- | --- | --- |
| `vae_rmsnorm_f32_to_f16` | `x` `[M, H]` FP32；`w` `[H]` FP32；`eps` float | `y_out` `[M, H]` FP16 | `H % 128 == 0`，支持任意 `M >= 0`。 |
| `vae_scale_add_rmsnorm_f32_f16` | `res` `[M, H]` FP32；`upd` `[M, H]` FP16；`scale`、`norm_w` `[H]` FP32；`eps` float | `res_out` `[M, H]` FP32（可与 `res` 复用）；`y_out` `[M, H]` FP16 | `H % 128 == 0`，支持任意 `M >= 0`。 |
| `vae_scale_add_f32_f16` | `res` `[M, H]` FP32；`upd` `[M, H]` FP16；`scale` `[H]` FP32 | `res_out` `[M, H]` FP32（可与 `res` 复用） | `H % 128 == 0`，支持任意 `M >= 0`。 |
| `vae_qkv_qknorm_rope_bsnd` | `qkv` `[M, heads, 3*64]` FP16；`cos64`、`sin64` `[seq_len, 64]` FP32；`shuf` `[64]` uint32；`seq_len` int；`eps` float | `q_out`、`k_out`、`v_out` `[M, heads, 64]` FP16 | 按 `row % seq_len` 索引 batch 共享 RoPE 表。 |
| `build_vae_cos_sin_64` | `cos`、`sin`：`[1, S, 1, 48]`、batch 共享 `[B, S, 1, 48]`、`[S, 1, 48]` 或 `[S, 48]` | 返回 `(cos64, sin64)` `[S, 64]` FP32 | 要求 batch 内共享同一 RoPE 表；若不同样本位置表不一致则抛出 `ValueError`。 |
| `audio_upsample1d_k12_s2` | `xp` `[N, W_in]` FP32；`w_eo` `[16]` FP32；`sh_a`、`sh_b` `[6, 64]` uint32；`l_blk` int；`bt=512` | `y_out` `[N, W_out]` FP32 | 要求 `bt > 0`、`bt % 64 == 0`、`W_in >= l_blk * bt + 6` 且 `W_out >= 2 * l_blk * bt`；传入 `W_in >= l_blk * bt + 64` 可在 TileLang 后端避免右侧零填充拷贝。 |

## tilelang 后端

仅在 Ascend 950（`arch35`）且安装 TileLang-Ascend + CANN 9.2+（`asc_simd.h`、`bisheng`、`ld.lld`）时可用，采用 DaVinci v5 `T.SimdVF` 与 Cube+Vector `MixedKernel` 流水线及 Zero-NaN ceiling-scale MXFP8 量化（保证 `|x * inv_scale| <= 448.0`）。

## torch_native 后端

独立 PyTorch 参考实现，用于精度比对与无 TileLang 时的自动回退。因 `arch22` 上 `aclnnCast` 不支持 `torch.float8_e4m3fn`，MXFP8 算子仅注册在 `arch35`。

## 调用示例

```python
import torch
import torch_npu  # noqa: F401
from sgl_kernel_npu.operators.diffusion import minimax_h3 as mh3

dev = torch.device("npu")

# 1. DiT RMSNorm + 索引 AdaLN + MXFP8（arch35）
m, hidden = 64, 5376
x = torch.randn(m, hidden, device=dev, dtype=torch.bfloat16)
shift = torch.randn(2, hidden, device=dev, dtype=torch.bfloat16)
w_scale = torch.ones(2, hidden, device=dev, dtype=torch.float32)
indices = torch.zeros(m, device=dev, dtype=torch.int32)
q_out = torch.empty(m, hidden, device=dev, dtype=torch.uint8)
sc_out = torch.empty(m, hidden // 32, device=dev, dtype=torch.uint8)
mh3.rmsnorm_indexed_adaln_mxfp8(x, shift, w_scale, indices, q_out, sc_out, 1e-6)

# 2. VideoVAE FP32 RMSNorm -> FP16（arch22 / arch35）
res = torch.randn(16, 2048, device=dev, dtype=torch.float32)
nw = torch.ones(2048, device=dev, dtype=torch.float32)
y = torch.empty(16, 2048, device=dev, dtype=torch.float16)
mh3.vae_rmsnorm_f32_to_f16(res, nw, y, 1e-5)
```
