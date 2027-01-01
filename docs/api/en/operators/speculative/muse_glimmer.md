# muse_glimmer (Ascend 950 / arch35 TileLang Suite)

## Hardware support

### MXFP8 Operators (`fused_sigmoid_mul_mx_quant`, `fused_postnorm_add_prenorm_mxquant`)

| Implementation | arch22 | arch35 |
| --- | :---: | :---: |
| `tilelang` | Unsupported | Supported |
| `torch_native` | Unsupported | Supported |

### Non-MXFP8 Target, Logits & DFlash Draft Operators (`fused_split_qkv_qknorm_rope_kvcache`, `fused_split_qkv_qknorm_rope`, `tilelang_dflash_grouped_conv`, `fused_scale_softcap_to_fp32`, `fused_bf16_argmax`, `fused_bf16_topk16`, `fused_bf16_softcap_lse`, `fused_dflash_sparse_chain_accept`, `fused_draft_split_qkv_qknorm_rope`, `fused_draft_split_qkv_qknorm_rope_kvcache`, `fused_dflash_conv_finish_add_rmsnorm`, `fused_draft_kv_knorm_rope_store`, `fused_draft_kv_knorm_rope_store_all_layers`, `fused_dflash_selector_walk_and_confidence`)

| Implementation | arch22 | arch35 |
| --- | :---: | :---: |
| `tilelang` | Unsupported | Supported |
| `torch_native` | Supported | Supported |

`auto` selects `tilelang` on `arch35` when TileLang-Ascend (CANN 9.2+) is importable and `SGL_NPU_DISABLE_TILELANG != 1` (falling back to `torch_native` if TileLang cannot be imported or when an input geometry falls outside the TileLang fast path); on `arch22`, `auto` selects `torch_native` for non-MXFP8 operators and rejects MXFP8 operators with `UnsupportedGenerationError`.

## Signatures

```python
from sgl_kernel_npu.operators.speculative import muse_glimmer as mg

# Target model fused QKV / MXFP8 residual-norm operators
def fused_split_qkv_qknorm_rope_kvcache(qkv, num_q_heads, num_kv_heads, head_dim, eps, k_cache, v_cache, kv_loc, positions=None, cos_sin_cache=None, q_chunks=None, *, impl="auto"): ...
def fused_split_qkv_qknorm_rope(qkv, num_q_heads, num_kv_heads, head_dim, eps, positions=None, cos_sin_cache=None, q_chunks=None, *, impl="auto"): ...
def fused_sigmoid_mul_mx_quant(x, gate_src, gate_offset=0, *, impl="auto"): ...
def fused_postnorm_add_prenorm_mxquant(delta, residual, w_post, w_pre, eps_post, eps_pre, *, impl="auto"): ...

# Logits post-processing, deferred argmax, sparse non-greedy verify, and DFlash candidate topk16
def fused_scale_softcap_to_fp32(logits, valid_vocab, logit_scale, softcap, out=None, *, impl="auto"): ...
def fused_bf16_argmax(logits, valid_vocab, logit_scale=None, softcap=None, *, impl="auto"): ...
def fused_bf16_topk16(logits, k, valid_vocab, *, impl="auto"): ...
def fused_bf16_softcap_lse(logits, temperatures, valid_vocab, logit_scale=None, softcap=None, row_max=None, *, impl="auto"): ...
def fused_dflash_sparse_chain_accept(*, topk_vals, topk_ids, full_lse, candidates, candidate_ids, q_rows, temperatures, top_ks, top_ps, min_ps, coins, coins_final, starts, vlens, compact_mode, need_top_p, need_min_p, logit_scale=None, softcap=None, impl="auto"): ...

# DFlash draft model fused operators
def tilelang_dflash_grouped_conv(hidden_states, coef_all, base, side, block_size, group_size, taps, *, impl="auto"): ...
def fused_draft_split_qkv_qknorm_rope(qkv, positions, cos_sin_cache, q_weight, k_weight, num_q_heads, num_kv_heads, head_dim, eps, *, impl="auto"): ...
def fused_draft_split_qkv_qknorm_rope_kvcache(qkv, positions, cos_sin_cache, q_weight, k_weight, k_cache, v_cache, kv_loc, num_q_heads, num_kv_heads, head_dim, eps, *, impl="auto"): ...
def fused_dflash_conv_finish_add_rmsnorm(hidden_states, coef_all, base, residual, norm_weight, eps, block_size, group_size, taps, *, impl="auto"): ...
def fused_draft_kv_knorm_rope_store(kv_all, col_offset, positions, cos_sin_cache, k_weight, k_cache, v_cache, cache_loc, num_kv_heads, head_dim, eps, commit_lens=None, block_size=0, *, impl="auto"): ...
def fused_draft_kv_knorm_rope_store_all_layers(kv_all, positions, cos_sin_cache, k_weights_stacked, k_caches, v_caches, cache_loc, num_kv_heads, head_dim, eps, commit_lens=None, block_size=0, *, impl="auto"): ...
def fused_dflash_selector_walk_and_confidence(*, predecessor_codebook, successor_codebook, hidden_proj, candidate_ids, unary_logits, anchor_token_ids, uniforms, temperatures, greedy_mask, tokens_out, candidate_out, q_out, slope=None, intercepts=None, features_out=None, confidence_out=None, impl="auto"): ...
```

## Parameters and return value contracts

### Target & Residual-Stream Operators

| Operator | Inputs (shape, dtype) | Outputs (shape, dtype) | Constraints & notes |
| --- | --- | --- | --- |
| `fused_split_qkv_qknorm_rope_kvcache` | `qkv` `[R, C]` BF16; `k_cache`, `v_cache` BF16; `kv_loc` `[R]` int32/int64; optional `positions` `[R]`, `cos_sin_cache` `[P, 128]` BF16/FP32 | `q_out` `[R, Hq*128]` BF16; updates `k_cache`/`v_cache` in place for `kv_loc >= 0` | `tilelang`: `head_dim == 128`, `0 < num_q_heads <= 64`, `0 < num_kv_heads <= 32`; returns `None` if preconditions fail. |
| `fused_split_qkv_qknorm_rope` | `qkv` `[R, C]` BF16; optional `positions` `[R]`, `cos_sin_cache` `[P, 128]` BF16/FP32 | `(q_out, k_out, v_out)` BF16 | `tilelang`: `head_dim == 128`, `0 < num_q_heads <= 64`, `0 < num_kv_heads <= 32`. |
| `fused_sigmoid_mul_mx_quant` | `x` `[R, H]` BF16; `gate_src` `[R, S]` BF16; `gate_offset` int | `(qx, xs)` where `qx` `[R, H]` `float8_e4m3fn`, `xs` `[R, H//64, 2]` `uint8` | `tilelang`: `H % 64 == 0`, `H <= 8192`. `arch35` only. |
| `fused_postnorm_add_prenorm_mxquant` | `delta`, `residual` `[R, H]` BF16; `w_post`, `w_pre` `[H]` BF16; `eps_post`, `eps_pre` float | `((qx, xs), res_out)` where `res_out` `[R, H]` BF16 | `tilelang`: `H % 64 == 0`, `H <= 8192`. Accumulates pre-norm RMS from BF16-rounded `res_out` for exact cancellation parity. `arch35` only. |

### Logits & Candidate Selection Operators

| Operator | Inputs (shape, dtype) | Outputs (shape, dtype) | Constraints & notes |
| --- | --- | --- | --- |
| `fused_scale_softcap_to_fp32` | `logits` `[R, V_pad]` BF16; `valid_vocab` int; `logit_scale` Optional[float]; `softcap` float; optional `out` `[R, valid_vocab]` FP32 | `[R, valid_vocab]` FP32 | Preserves BF16 rounding of `apply_logit_scale` (`bf16(fp32(x) * scale)`) before FP32 tanh softcapping when `logit_scale != 1.0`. `tilelang`: `valid_vocab % 64 == 0`. |
| `fused_bf16_argmax` | `logits` `[R, V_pad]` BF16; `valid_vocab` int; `logit_scale` Optional[float]; `softcap` Optional[float] | `[R]` int64 | Preserves BF16 scale rounding and softcap tie-breaking (lowest index wins). `tilelang`: `valid_vocab % 64 == 0`, `logit_scale > 0` if set. |
| `fused_bf16_topk16` | `logits` `[R, V_pad]` BF16; `k=16`; `valid_vocab` int | `(vals, ids)` where `vals` `[R, 16]` BF16, `ids` `[R, 16]` int32 | NaN-safe (replaces NaNs with `-inf`), distinct in-range indices `[0, valid_vocab)`, lowest-index tie-breaking. `tilelang`: `k == 16`, `R >= 24`, `valid_vocab % 64 == 0`. |
| `fused_bf16_softcap_lse` | `logits` `[R, V_pad]` BF16; `temperatures` `[R]` FP32; `valid_vocab` int; optional `logit_scale`, `softcap`, `row_max` `[R]` FP32 | `[R]` FP32 | Single-pass streaming `logsumexp(softcap(logits * scale) / temp)` with zero `[R, V]` FP32 allocation. `tilelang`: `valid_vocab % 64 == 0`. |
| `fused_dflash_sparse_chain_accept` | `topk_vals` `[T, K]` BF16, `topk_ids` `[T, K]` int64, `full_lse` `[T]` FP32, `candidates`, `candidate_ids`, `q_rows`, per-req sampling params, `coins`, `starts`, `vlens` | `(num_correct, bonus_out, cap_trim)` (`int32`, `int64`, `int32` `[B]`) | Single-launch UB sparse chain rejection sampling + exact joint `top_k + top_p` / `min_p` + residual bonus (`1 <= K <= 128`). |

### DFlash Draft Operators

| Operator | Inputs (shape, dtype) | Outputs (shape, dtype) | Constraints & notes |
| --- | --- | --- | --- |
| `tilelang_dflash_grouped_conv` | `hidden_states` `[R, H]` BF16; `coef_all` `[R, 4, H//G]` BF16; `base` `[2, H]` BF16; `side`, `block_size`, `group_size`, `taps` | `[R, H]` BF16 | `tilelang`: `taps == 2`, `group_size in {8, 16, 32}`, `H % 64 == 0`, `H <= 8192`. |
| `fused_draft_split_qkv_qknorm_rope` | `qkv` `[R, C]` BF16; `positions` `[R]`; `cos_sin_cache` `[P, 128]`; `q_weight`, `k_weight` `[128]` | `(q_out, k_out, v_out)` BF16 | Weighted QK-RMSNorm + NeoX RoPE. `tilelang`: `head_dim == 128`, `0 < num_q_heads <= 64`, `0 < num_kv_heads <= 32`. |
| `fused_draft_split_qkv_qknorm_rope_kvcache` | Same as above + `k_cache`, `v_cache` BF16; `kv_loc` `[R]` | `q_out` `[R, Hq*128]` BF16; updates KV caches in place for `kv_loc >= 0` | `tilelang`: `head_dim == 128`, `0 < num_q_heads <= 64`, `0 < num_kv_heads <= 32`. |
| `fused_dflash_conv_finish_add_rmsnorm` | `hidden_states`, `residual` `[R, H]` BF16; `coef_all` `[R, 4, H//G]` BF16; `base` `[2, H]` BF16; `norm_weight` `[H]` BF16 | `(norm_out, res_out)` BF16 | Fuses side-1 grouped conv + residual add + RMSNorm (from BF16-rounded `res_out`). `tilelang`: `taps == 2`, `group_size in {8, 16, 32}`, `H % 64 == 0`, `H <= 8192`. |
| `fused_draft_kv_knorm_rope_store` | `kv_all` `[R, C]` BF16; `col_offset`; `positions`; `cos_sin_cache`; `k_weight`; `k_cache`, `v_cache`; `cache_loc`; optional `commit_lens` `[B]` int32, `block_size` | `bool` (`True` if stored; updates KV caches in place for `cache_loc > 0`) | Returns `False` without modifying caches if `commit_lens` is given with `block_size <= 0` or mismatched row count. |
| `fused_draft_kv_knorm_rope_store_all_layers` | `kv_all` `[R, 10*Hkv*128]` BF16; `positions`; `cos_sin_cache`; `k_weights_stacked` `[5, 128]`; 5-element lists `k_caches`, `v_caches`; `cache_loc`; optional `commit_lens`, `block_size` | `bool` (`True` if stored; updates all 5 KV caches in place in one launch) | Single-launch 5-layer version of `fused_draft_kv_knorm_rope_store`. |
| `fused_dflash_selector_walk_and_confidence` | Codebooks `[V, R]` BF16; `hidden_proj` `[B, G, R]` BF16; `candidate_ids`, `unary_logits`, `anchor_token_ids`, `uniforms`, `temperatures`, `greedy_mask`; optional `slope`, `intercepts` | `bool` (writes `tokens_out`, `candidate_out`, `q_out`, and optional `features_out` / `confidence_out` in place) | Fuses on-the-fly lattice row evaluation, path sampling, optional acceptance prediction, and narrowed-width zero-padding (`R % 256 == 0`, `R <= 1024`). |

## tilelang

Available on Ascend 950 (`arch35`) with TileLang-Ascend and CANN 9.2+ (`asc_simd.h`, `bisheng`, `ld.lld`). Uses DaVinci v5 `T.SimdVF` register SIMD pipelines with dynamic row counts and per-geometry compilation caching. Explicit `impl="tilelang"` returns `None` (or `False` for `fused_draft_kv_knorm_rope_store`) when an input falls outside the TileLang fast-path preconditions so callers can delegate to native paths cleanly.

## torch_native

Independent PyTorch reference implementation for accuracy verification and automatic fallback. MXFP8 operators (`fused_sigmoid_mul_mx_quant`, `fused_postnorm_add_prenorm_mxquant`) require `arch35` because `float8_e4m3fn` cast is unsupported on `arch22`.

## Example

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
