// Host launch guard for the fused LoopLM dual-bank sparse attention operator.
// Two bisheng-compiled kernel variants (bf16 and fp8_e4m3 KV) are archived
// next to this file; this guard validates the shared parameters and forwards
// to the variant the caller selected from the runtime KV dtype.
#include <acl/acl.h>

extern "C" aclError cce_looplm_sfa_launch(void *q, void *qr, void *kv1, void *kr1, void *kv2, void *kr2, void *ids1,
                                          void *ids2, void *block_table, void *block_table_cur, void *q_ends,
                                          void *kv_lens, void *out, void *max_out, void *sum_out, int heads, int tokens,
                                          int batch, int max_pages, int max_pages_cur, int prefix_pages,
                                          int current_pages, int page_size, int kv_stride1, int kr_stride1,
                                          int kv_stride2, int kr_stride2, float scale, int groups, int splits,
                                          int split_tiles, aclrtStream stream);

// fp8 variant: same entry signature, compiled from the same .cce with
// CCE_KV_FP8 and macro-renamed symbols (see CMakeLists.txt). The pool row is
// the 656-byte packed record [latent fp8 | rope bf16 | 4 x fp32 scale], so
// kv_stride is in BYTES and the rope/scales are read from inside `kv`.
extern "C" aclError cce_looplm_sfa_launch_fp8(void *q, void *qr, void *kv1, void *kr1, void *kv2, void *kr2,
                                              void *ids1, void *ids2, void *block_table, void *block_table_cur,
                                              void *q_ends, void *kv_lens, void *out, void *max_out, void *sum_out,
                                              int heads, int tokens, int batch, int max_pages, int max_pages_cur,
                                              int prefix_pages, int current_pages, int page_size, int kv_stride1,
                                              int kr_stride1, int kv_stride2, int kr_stride2, float scale, int groups,
                                              int splits, int split_tiles, aclrtStream stream);

// Split-K merge: combines the per-split partial out/max/sum. The merge kernel
// is dtype-agnostic (f32 partials in, one bf16 cast out) so each KV variant
// compiles its own copy; the fp8 object renames its symbols (see CMakeLists).
extern "C" aclError cce_looplm_sfa_merge_launch(void *partial_out, void *partial_max, void *partial_sum,
                                                void *out, void *max_out, void *sum_out, int rows, int splits,
                                                int groups, aclrtStream stream);
extern "C" aclError cce_looplm_sfa_merge_launch_fp8(void *partial_out, void *partial_max, void *partial_sum,
                                                    void *out, void *max_out, void *sum_out, int rows, int splits,
                                                    int groups, aclrtStream stream);

extern "C" aclError cce_launch_looplm_sfa(void *q, void *qr, void *kv1, void *kr1, void *kv2, void *kr2, void *ids1,
                                          void *ids2, void *block_table, void *block_table_cur, void *q_ends,
                                          void *kv_lens, void *out, void *max_out, void *sum_out, int heads, int tokens,
                                          int batch, int max_pages, int max_pages_cur, int prefix_pages,
                                          int current_pages, int page_size, int kv_stride1, int kr_stride1,
                                          int kv_stride2, int kr_stride2, float scale, int groups, int kv_fp8,
                                          int splits, int split_tiles, void *final_out, void *final_max,
                                          void *final_sum, aclrtStream stream)
{
    if (tokens <= 0 || batch <= 0 || groups <= 0) return ACL_ERROR_INVALID_PARAM;
    if (heads <= 0 || heads % 64 != 0) return ACL_ERROR_INVALID_PARAM;
    // Row pitch per pool. bf16 counts elements and must be a multiple of 16
    // (32B); the fp8 variant counts bytes, the row starts are only required to
    // keep the 4B scale read legal because the gather uses the byte-granular
    // 1B-aligned-source copy.
    const int pitch_align = kv_fp8 ? 4 : 16;
    if (kv_stride1 <= 0 || kv_stride2 <= 0) return ACL_ERROR_INVALID_PARAM;
    if (!kv_fp8 && (kr_stride1 <= 0 || kr_stride2 <= 0)) return ACL_ERROR_INVALID_PARAM;
    if (kv_stride1 % pitch_align || kv_stride2 % pitch_align) return ACL_ERROR_INVALID_PARAM;
    if (!kv_fp8 && (kr_stride1 % pitch_align || kr_stride2 % pitch_align)) return ACL_ERROR_INVALID_PARAM;
    // Two independent page-id spaces: the prefix table addresses the
    // full-length bank-1 pool, the current table addresses the bank-2 pool
    // (the window sub-pool under hybrid SWA). Both widths and both pool page
    // counts must be positive; the kernel bounds every resolved page id by
    // its bank's page count, so an unset count is rejected here rather than
    // silently turning every gather into pool row 0.
    if (max_pages <= 0 || max_pages_cur <= 0 || page_size <= 0) return ACL_ERROR_INVALID_PARAM;
    if (prefix_pages <= 0 || current_pages <= 0) return ACL_ERROR_INVALID_PARAM;
    // The softmax statistics come as a pair: both present or both null (a
    // caller that merges nothing downstream skips the fold and the drains).
    if ((max_out == nullptr) != (sum_out == nullptr)) return ACL_ERROR_INVALID_PARAM;
    // Split-K: `splits` divides the 16 bank-1 candidate tiles (the compiled
    // contract fixes top-2048 at 128-candidate tiles) and the last split also
    // owns the bank-2 window tile. Both KV variants implement it: the merge
    // kernel is dtype-agnostic, only its symbols differ. A split launch always
    // needs the partial statistics: they feed the merge denominator even when
    // the caller asks for no final statistics.
    if (splits != 1 && splits != 2 && splits != 4) return ACL_ERROR_INVALID_PARAM;
    if (split_tiles <= 0 || split_tiles * splits != 16) return ACL_ERROR_INVALID_PARAM;
    if (splits > 1 && (max_out == nullptr || final_out == nullptr)) return ACL_ERROR_INVALID_PARAM;
    if ((final_max == nullptr) != (final_sum == nullptr)) return ACL_ERROR_INVALID_PARAM;
    aclError status;
    if (kv_fp8) {
        status = cce_looplm_sfa_launch_fp8(q, qr, kv1, kr1, kv2, kr2, ids1, ids2, block_table, block_table_cur,
                                           q_ends, kv_lens, out, max_out, sum_out, heads, tokens, batch, max_pages,
                                           max_pages_cur, prefix_pages, current_pages, page_size, kv_stride1,
                                           kr_stride1, kv_stride2, kr_stride2, scale, groups, splits, split_tiles,
                                           stream);
    } else {
        status = cce_looplm_sfa_launch(q, qr, kv1, kr1, kv2, kr2, ids1, ids2, block_table, block_table_cur, q_ends,
                                       kv_lens, out, max_out, sum_out, heads, tokens, batch, max_pages, max_pages_cur,
                                       prefix_pages, current_pages, page_size, kv_stride1, kr_stride1, kv_stride2,
                                       kr_stride2, scale, groups, splits, split_tiles, stream);
    }
    if (status != ACL_SUCCESS || splits == 1) return status;
    if (kv_fp8) {
        return cce_looplm_sfa_merge_launch_fp8(out, max_out, sum_out, final_out, final_max, final_sum, tokens * heads,
                                               splits, groups, stream);
    }
    return cce_looplm_sfa_merge_launch(out, max_out, sum_out, final_out, final_max, final_sum, tokens * heads, splits,
                                       groups, stream);
}
