#pragma once

#include <acl/acl.h>
#include <cstdint>

extern "C" {

// Single-pass HBM-saturated Top-K along last dimension for large vocabularies (e.g. V=248320, K=16).
// dtype_code: 0 = bfloat16, 1 = float16, 2 = float32.
// When num_splits > 1, ws_vals is float[num_rows * num_splits * k] and ws_ids is int64_t[num_rows * num_splits * k].
aclError cce_launch_vocab_topk(
    const void *scores,
    void *out_vals,
    void *out_ids,
    void *ws_vals,
    void *ws_ids,
    int64_t num_rows,
    int64_t vocab_size,
    int32_t k,
    int32_t num_splits,
    int32_t dtype_code,
    aclrtStream stream);

// Recommended V-split count for current hardware AIV count.
int32_t cce_vocab_topk_num_splits(int64_t num_rows, int64_t vocab_size, int32_t k);

// Fused DFlash2 CandidateSelector.sample_path lattice walk (greedy + temperature sampling).
// scores_dtype_code: 0 = bfloat16, 1 = float16, 2 = float32.
aclError cce_launch_dflash_selector_walk(
    const void *scores,
    const void *candidate_ids,
    const void *uniforms,
    const void *temperatures,
    const void *greedy_mask,
    void *out_tokens,
    void *out_q_rows,
    int32_t batch_size,
    int32_t slots,
    int32_t top_k,
    int32_t scores_dtype_code,
    aclrtStream stream);

// Packed KV cache-slot gather: out_cache_loc[offset : offset + len] = token_pool[row, start:end]
aclError cce_launch_cache_loc_update(
    const void *req_pool_indices,
    const void *token_pool,
    const void *start_offset,
    const void *end_offset,
    void *out_cache_loc,
    int64_t batch_size,
    int64_t row_width,
    int32_t req_idx_is_int64,
    aclrtStream stream);

// Packed KV cache-slot scatter: token_pool[row, start:end] = out_cache_loc[offset : offset + len]
aclError cce_launch_cache_loc_assign(
    const void *req_pool_indices,
    void *token_pool,
    const void *start_offset,
    const void *end_offset,
    const void *out_cache_loc,
    int64_t batch_size,
    int64_t row_width,
    int32_t req_idx_is_int64,
    aclrtStream stream);

}  // extern "C"
