// Host dispatch for the CCE sparse flash attention operator: selects the
// bisheng-compiled kernel variant matching the runtime head count. The four
// variant launchers live in the bisheng objects archived next to this file.
#include <acl/acl.h>
#include "sgl_log.h"

#define DECLARE_VARIANT(H)                                                                                            \
    extern "C" aclError cce_launch_sfa_h##H(void *, void *, void *, void *, void *, void *, void *, void *, int, int, \
                                            int, aclrtStream)
DECLARE_VARIANT(16);
DECLARE_VARIANT(32);
DECLARE_VARIANT(64);
DECLARE_VARIANT(128);

extern "C" aclError cce_launch_sfa(void *q, void *qr, void *kv, void *kr, void *ids, void *out, void *maximum,
                                   void *sum, int heads, int queries, int groups, aclrtStream stream)
{
    SGL_LOG_DEBUG("op[cce_sparse_flash_attention] dispatch: heads=%d queries=%d groups=%d", heads, queries, groups);
    if (queries <= 0 || groups <= 0) {
        SGL_LOG_ERROR("op[cce_sparse_flash_attention] invalid launch shape: heads=%d queries=%d groups=%d", heads,
                      queries, groups);
        return ACL_ERROR_INVALID_PARAM;
    }
    switch (heads) {
#define DISPATCH(H) \
    case H:         \
        return cce_launch_sfa_h##H(q, qr, kv, kr, ids, out, maximum, sum, heads, queries, groups, stream)
        DISPATCH(16);
        DISPATCH(32);
        DISPATCH(64);
        DISPATCH(128);
#undef DISPATCH
        default:
            SGL_LOG_ERROR("op[cce_sparse_flash_attention] unsupported head count: heads=%d (supported: 16,32,64,128)",
                          heads);
            return ACL_ERROR_INVALID_PARAM;
    }
}
