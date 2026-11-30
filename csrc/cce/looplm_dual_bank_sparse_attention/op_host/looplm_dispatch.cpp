// Host launch guard for the fused LoopLM dual-bank sparse attention operator.
// The bisheng-compiled kernel launcher lives in the CCE object archived next
// to this file; there is a single kernel variant, so this is a thin parameter
// check plus forward (no variant dispatch).
#include <acl/acl.h>

extern "C" aclError cce_looplm_sfa_launch(void *q, void *qr, void *kv1, void *kr1, void *kv2, void *kr2, void *ids1,
                                          void *ids2, void *block_table, void *q_prefix, void *kv_lens, void *out,
                                          void *max_out, void *sum_out, int heads, int tokens, int batch, int max_pages,
                                          int page_size, float scale, int groups, aclrtStream stream);

extern "C" aclError cce_launch_looplm_sfa(void *q, void *qr, void *kv1, void *kr1, void *kv2, void *kr2, void *ids1,
                                          void *ids2, void *block_table, void *q_prefix, void *kv_lens, void *out,
                                          void *max_out, void *sum_out, int heads, int tokens, int batch, int max_pages,
                                          int page_size, float scale, int groups, aclrtStream stream)
{
    if (tokens <= 0 || batch <= 0 || groups <= 0) return ACL_ERROR_INVALID_PARAM;
    if (heads <= 0 || heads % 64 != 0) return ACL_ERROR_INVALID_PARAM;
    if (max_pages <= 0 || page_size <= 0) return ACL_ERROR_INVALID_PARAM;
    return cce_looplm_sfa_launch(q, qr, kv1, kr1, kv2, kr2, ids1, ids2, block_table, q_prefix, kv_lens, out, max_out,
                                 sum_out, heads, tokens, batch, max_pages, page_size, scale, groups, stream);
}
