// Host launch guard for the fused LoopLM dual-bank sparse attention operator.
// The bisheng-compiled kernel launcher lives in the CCE object archived next
// to this file; there is a single kernel variant, so this is a thin parameter
// check plus forward (no variant dispatch).
#include <acl/acl.h>

extern "C" aclError cce_looplm_sfa_launch(void *q, void *qr, void *kv1, void *kr1, void *kv2, void *kr2, void *ids1,
                                          void *ids2, void *block_table, void *block_table_cur, void *q_ends,
                                          void *kv_lens, void *out, void *max_out, void *sum_out, int heads, int tokens,
                                          int batch, int max_pages, int max_pages_cur, int prefix_pages,
                                          int current_pages, int page_size, int kv_stride1, int kr_stride1,
                                          int kv_stride2, int kr_stride2, float scale, int groups, aclrtStream stream);

extern "C" aclError cce_launch_looplm_sfa(void *q, void *qr, void *kv1, void *kr1, void *kv2, void *kr2, void *ids1,
                                          void *ids2, void *block_table, void *block_table_cur, void *q_ends,
                                          void *kv_lens, void *out, void *max_out, void *sum_out, int heads, int tokens,
                                          int batch, int max_pages, int max_pages_cur, int prefix_pages,
                                          int current_pages, int page_size, int kv_stride1, int kr_stride1,
                                          int kv_stride2, int kr_stride2, float scale, int groups, aclrtStream stream)
{
    if (tokens <= 0 || batch <= 0 || groups <= 0) return ACL_ERROR_INVALID_PARAM;
    if (heads <= 0 || heads % 64 != 0) return ACL_ERROR_INVALID_PARAM;
    // Row pitch per pool, in bf16 elements. A multiple of 16 keeps every row
    // base 32B-aligned, which the 32B-block gather DMA relies on.
    if (kv_stride1 <= 0 || kr_stride1 <= 0 || kv_stride2 <= 0 || kr_stride2 <= 0) return ACL_ERROR_INVALID_PARAM;
    if (kv_stride1 % 16 || kr_stride1 % 16 || kv_stride2 % 16 || kr_stride2 % 16) return ACL_ERROR_INVALID_PARAM;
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
    return cce_looplm_sfa_launch(q, qr, kv1, kr1, kv2, kr2, ids1, ids2, block_table, block_table_cur, q_ends, kv_lens,
                                 out, max_out, sum_out, heads, tokens, batch, max_pages, max_pages_cur, prefix_pages,
                                 current_pages, page_size, kv_stride1, kr_stride1, kv_stride2, kr_stride2, scale,
                                 groups, stream);
}
