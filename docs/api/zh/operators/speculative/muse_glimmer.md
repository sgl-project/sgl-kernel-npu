# muse_glimmer（Ascend 950 / arch35 TileLang 融合算子套件）

## 硬件支持

### MXFP8 算子（`fused_sigmoid_mul_mx_quant`、`fused_postnorm_add_prenorm_mxquant`）

| 实现 | arch22 | arch35 |
| --- | :---: | :---: |
| `tilelang` | 不支持 | 支持 |
| `torch_native` | 不支持 | 支持 |

### 非 MXFP8 Target、Logits 与 DFlash Draft 算子（`fused_split_qkv_qknorm_rope_kvcache`、`fused_split_qkv_qknorm_rope`、`tilelang_dflash_grouped_conv`、`fused_scale_softcap_to_fp32`、`fused_bf16_argmax`、`fused_bf16_topk16`、`fused_bf16_softcap_lse`、`fused_dflash_sparse_chain_accept`、`fused_draft_split_qkv_qknorm_rope`、`fused_draft_split_qkv_qknorm_rope_kvcache`、`fused_dflash_conv_finish_add_rmsnorm`、`fused_draft_kv_knorm_rope_store`、`fused_draft_kv_knorm_rope_store_all_layers`、`fused_dflash_selector_walk_and_confidence`）

| 实现 | arch22 | arch35 |
| --- | :---: | :---: |
| `tilelang` | 不支持 | 支持 |
| `torch_native` | 支持 | 支持 |

`auto` 在 `arch35` 且 TileLang-Ascend（CANN 9.2+）可导入且未设置 `SGL_NPU_DISABLE_TILELANG=1` 时自动调度至 `tilelang`（若导入失败或输入几何超出 TileLang 快路径约束则自动回退至 `torch_native`）；在 `arch22` 上非 MXFP8 算子自动调度至 `torch_native`，MXFP8 算子抛出 `UnsupportedGenerationError`。

## 接口签名

```python
from sgl_kernel_npu.operators.speculative import muse_glimmer as mg

# Target 模型 QKV / MXFP8 残差归一化融合算子
def fused_split_qkv_qknorm_rope_kvcache(qkv, num_q_heads, num_kv_heads, head_dim, eps, k_cache, v_cache, kv_loc, positions=None, cos_sin_cache=None, q_chunks=None, *, impl="auto"): ...
def fused_split_qkv_qknorm_rope(qkv, num_q_heads, num_kv_heads, head_dim, eps, positions=None, cos_sin_cache=None, q_chunks=None, *, impl="auto"): ...
def fused_sigmoid_mul_mx_quant(x, gate_src, gate_offset=0, *, impl="auto"): ...
def fused_postnorm_add_prenorm_mxquant(delta, residual, w_post, w_pre, eps_post, eps_pre, *, impl="auto"): ...

# Logits 后处理、延迟 argmax、稀疏非贪心验证与 DFlash 候选 topk16 算子
def fused_scale_softcap_to_fp32(logits, valid_vocab, logit_scale, softcap, out=None, *, impl="auto"): ...
def fused_bf16_argmax(logits, valid_vocab, logit_scale=None, softcap=None, *, impl="auto"): ...
def fused_bf16_topk16(logits, k, valid_vocab, *, impl="auto"): ...
def fused_bf16_softcap_lse(logits, temperatures, valid_vocab, logit_scale=None, softcap=None, row_max=None, *, impl="auto"): ...
def fused_dflash_sparse_chain_accept(*, topk_vals, topk_ids, full_lse, candidates, candidate_ids, q_rows, temperatures, top_ks, top_ps, min_ps, coins, coins_final, starts, vlens, compact_mode, need_top_p, need_min_p, logit_scale=None, softcap=None, impl="auto"): ...

# DFlash Draft 模型融合算子
def tilelang_dflash_grouped_conv(hidden_states, coef_all, base, side, block_size, group_size, taps, *, impl="auto"): ...
def fused_draft_split_qkv_qknorm_rope(qkv, positions, cos_sin_cache, q_weight, k_weight, num_q_heads, num_kv_heads, head_dim, eps, *, impl="auto"): ...
def fused_draft_split_qkv_qknorm_rope_kvcache(qkv, positions, cos_sin_cache, q_weight, k_weight, k_cache, v_cache, kv_loc, num_q_heads, num_kv_heads, head_dim, eps, *, impl="auto"): ...
def fused_dflash_conv_finish_add_rmsnorm(hidden_states, coef_all, base, residual, norm_weight, eps, block_size, group_size, taps, *, impl="auto"): ...
def fused_draft_kv_knorm_rope_store(kv_all, col_offset, positions, cos_sin_cache, k_weight, k_cache, v_cache, cache_loc, num_kv_heads, head_dim, eps, commit_lens=None, block_size=0, *, impl="auto"): ...
def fused_draft_kv_knorm_rope_store_all_layers(kv_all, positions, cos_sin_cache, k_weights_stacked, k_caches, v_caches, cache_loc, num_kv_heads, head_dim, eps, commit_lens=None, block_size=0, *, impl="auto"): ...
def fused_dflash_selector_walk_and_confidence(*, predecessor_codebook, successor_codebook, hidden_proj, candidate_ids, unary_logits, anchor_token_ids, uniforms, temperatures, greedy_mask, tokens_out, candidate_out, q_out, slope=None, intercepts=None, features_out=None, confidence_out=None, impl="auto"): ...
```

## 参数与返回值约定

### Target 与残差流算子

| 算子 | 输入（shape / dtype） | 输出（shape / dtype） | 约束与说明 |
| --- | --- | --- | --- |
| `fused_split_qkv_qknorm_rope_kvcache` | `qkv` `[R, C]` BF16；`k_cache`、`v_cache` BF16；`kv_loc` `[R]` int32/int64；可选 `positions` `[R]`、`cos_sin_cache` `[P, 128]` BF16/FP32 | `q_out` `[R, Hq*128]` BF16；原地写入 `kv_loc >= 0` 的 KV 缓存槽位 | `tilelang` 要求 `head_dim == 128`、`0 < num_q_heads <= 64`、`0 < num_kv_heads <= 32`，不满足时返回 `None`。 |
| `fused_split_qkv_qknorm_rope` | `qkv` `[R, C]` BF16；可选 `positions` `[R]`、`cos_sin_cache` `[P, 128]` BF16/FP32 | `(q_out, k_out, v_out)` BF16 | `tilelang` 要求 `head_dim == 128`、`0 < num_q_heads <= 64`、`0 < num_kv_heads <= 32`。 |
| `fused_sigmoid_mul_mx_quant` | `x` `[R, H]` BF16；`gate_src` `[R, S]` BF16；`gate_offset` int | `(qx, xs)`：`qx` `[R, H]` `float8_e4m3fn`，`xs` `[R, H//64, 2]` `uint8` | `tilelang` 要求 `H % 64 == 0`、`H <= 8192`。仅支持 `arch35`。 |
| `fused_postnorm_add_prenorm_mxquant` | `delta`、`residual` `[R, H]` BF16；`w_post`、`w_pre` `[H]` BF16；`eps_post`、`eps_pre` float | `((qx, xs), res_out)`，其中 `res_out` `[R, H]` BF16 | `tilelang` 要求 `H % 64 == 0`、`H <= 8192`；从 BF16 舍入后的 `res_out` 累计 pre-norm RMS 以保证与非融合路径的抵消一致性。仅支持 `arch35`。 |

### Logits 与候选筛选算子

| 算子 | 输入（shape / dtype） | 输出（shape / dtype） | 约束与说明 |
| --- | --- | --- | --- |
| `fused_scale_softcap_to_fp32` | `logits` `[R, V_pad]` BF16；`valid_vocab` int；`logit_scale` Optional[float]；`softcap` float；可选 `out` `[R, valid_vocab]` FP32 | `[R, valid_vocab]` FP32 | 当 `logit_scale != 1.0` 时在 FP32 tanh softcap 前保留 `apply_logit_scale` 的 BF16 舍入（`bf16(fp32(x) * scale)`）。`tilelang` 要求 `valid_vocab % 64 == 0`。 |
| `fused_bf16_argmax` | `logits` `[R, V_pad]` BF16；`valid_vocab` int；`logit_scale` Optional[float]；`softcap` Optional[float] | `[R]` int64 | 完整保留 BF16 缩放舍入与 softcap 饱和平局语义（取最小词表下标）。`tilelang` 要求 `valid_vocab % 64 == 0`，且非空 `logit_scale > 0`。 |
| `fused_bf16_topk16` | `logits` `[R, V_pad]` BF16；`k=16`；`valid_vocab` int | `(vals, ids)`：`vals` `[R, 16]` BF16，`ids` `[R, 16]` int32 | NaN 安全（将 NaN 视为 `-inf`），保证输出索引互异且全部位于 `[0, valid_vocab)`，平局按最小下标排序。`tilelang` 要求 `k == 16`、`R >= 24`、`valid_vocab % 64 == 0`。 |
| `fused_bf16_softcap_lse` | `logits` `[R, V_pad]` BF16；`temperatures` `[R]` FP32；`valid_vocab` int；可选 `logit_scale`、`softcap`、`row_max` `[R]` FP32 | `[R]` FP32 | 单遍流式计算 `logsumexp(softcap(logits * scale) / temp)`，零 `[R, V]` FP32 显存分配。`tilelang` 要求 `valid_vocab % 64 == 0`。 |
| `fused_dflash_sparse_chain_accept` | `topk_vals` `[T, K]` BF16、`topk_ids` `[T, K]` int64、`full_lse` `[T]` FP32、`candidates`、`candidate_ids`、`q_rows`、逐请求采样参数、`coins`、`starts`、`vlens` | `(num_correct, bonus_out, cap_trim)`（`int32`、`int64`、`int32` `[B]`） | 单次 Launch 片上 UB 完成稀疏链式拒绝采样、联合 `top_k + top_p` / `min_p` 截断与残差 bonus 采样（`1 <= K <= 128`）。 |

### DFlash Draft 算子

| 算子 | 输入（shape / dtype） | 输出（shape / dtype） | 约束与说明 |
| --- | --- | --- | --- |
| `tilelang_dflash_grouped_conv` | `hidden_states` `[R, H]` BF16；`coef_all` `[R, 4, H//G]` BF16；`base` `[2, H]` BF16；`side`、`block_size`、`group_size`、`taps` | `[R, H]` BF16 | `tilelang` 要求 `taps == 2`、`group_size in {8, 16, 32}`、`H % 64 == 0`、`H <= 8192`。 |
| `fused_draft_split_qkv_qknorm_rope` | `qkv` `[R, C]` BF16；`positions` `[R]`；`cos_sin_cache` `[P, 128]`；`q_weight`、`k_weight` `[128]` | `(q_out, k_out, v_out)` BF16 | 带权重 QK-RMSNorm + NeoX RoPE。`tilelang` 要求 `head_dim == 128`、`0 < num_q_heads <= 64`、`0 < num_kv_heads <= 32`。 |
| `fused_draft_split_qkv_qknorm_rope_kvcache` | 同上 + `k_cache`、`v_cache` BF16；`kv_loc` `[R]` | `q_out` `[R, Hq*128]` BF16；原地写入 `kv_loc >= 0` 的 KV 缓存槽位 | `tilelang` 要求 `head_dim == 128`、`0 < num_q_heads <= 64`、`0 < num_kv_heads <= 32`。 |
| `fused_dflash_conv_finish_add_rmsnorm` | `hidden_states`、`residual` `[R, H]` BF16；`coef_all` `[R, 4, H//G]` BF16；`base` `[2, H]` BF16；`norm_weight` `[H]` BF16 | `(norm_out, res_out)` BF16 | 融合 side=1 分组卷积 + 残差相加 + RMSNorm（基于 BF16 舍入后的 `res_out`）。`tilelang` 要求 `taps == 2`、`group_size in {8, 16, 32}`、`H % 64 == 0`、`H <= 8192`。 |
| `fused_draft_kv_knorm_rope_store` | `kv_all` `[R, C]` BF16；`col_offset`；`positions`；`cos_sin_cache`；`k_weight`；`k_cache`、`v_cache`；`cache_loc`；可选 `commit_lens` `[B]` int32、`block_size` | `bool`（成功写入返回 `True`，仅写入 `cache_loc > 0` 槽位） | 若提供 `commit_lens` 但 `block_size <= 0` 或行数不匹配，则不修改缓存直接返回 `False`。 |
| `fused_draft_kv_knorm_rope_store_all_layers` | `kv_all` `[R, 10*Hkv*128]` BF16；`positions`、`cos_sin_cache`、`k_weights_stacked` `[5, 128]`、5 层 `k_caches`/`v_caches` 列表、`cache_loc`；可选 `commit_lens`、`block_size` | `bool`（单次 Launch 原地写入全部 5 层 Draft KV 缓存） | `fused_draft_kv_knorm_rope_store` 的 5 层合并单次 Launch 版本。 |
| `fused_dflash_selector_walk_and_confidence` | 码本 `[V, R]` BF16；`hidden_proj` `[B, G, R]` BF16；`candidate_ids`、`unary_logits`、`anchor_token_ids`、`uniforms`、`temperatures`、`greedy_mask`；可选 `slope`、`intercepts` | `bool`（原地写入 `tokens_out`、`candidate_out`、`q_out` 及可选 `features_out`/`confidence_out`） | 融合单路径实时格点计算、路径采样、在线接受率置信度预测与缩窄宽度零填充（`R % 256 == 0`、`R <= 1024`）。 |

## tilelang 后端

仅在 Ascend 950（`arch35`）且安装 TileLang-Ascend + CANN 9.2+（`asc_simd.h`、`bisheng`、`ld.lld`）时可用，采用 DaVinci v5 `T.SimdVF` 寄存器 SIMD 流水线与按几何缓存的动态行数编译。显式指定 `impl="tilelang"` 时若输入不满足快路径前置条件会返回 `None`（`fused_draft_kv_knorm_rope_store` 返回 `False`），便于上层框架无缝回退。

## torch_native 后端

独立 PyTorch 参考实现，用于精度比对与无 TileLang 时的自动回退。因 `arch22` 不支持 `torch.float8_e4m3fn` 类型转换，MXFP8 算子（`fused_sigmoid_mul_mx_quant`、`fused_postnorm_add_prenorm_mxquant`）仅注册在 `arch35`。

## 调用示例

```python
import torch
import torch_npu  # noqa: F401
from sgl_kernel_npu.operators.speculative import muse_glimmer as mg

dev = torch.device("npu")
logits = torch.tensor(
    [[21.125, 21.25] + [0.0] * 62], dtype=torch.bfloat16, device=dev
)
scale = 0.19611613513818404
softcap = 30.0

fp32_logits = mg.fused_scale_softcap_to_fp32(logits, 64, scale, softcap)
token_ids = mg.fused_bf16_argmax(logits, 64, logit_scale=scale, softcap=softcap)
assert token_ids[0].item() == 0
```
