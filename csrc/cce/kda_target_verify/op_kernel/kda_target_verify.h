#pragma once
#include <acl/acl.h>
#include <cstdint>

struct KdaConfig {
    int batch, heads, steps, rows;
    int64_t q_stride, k_stride, v_stride, a_stride, b_stride;
    int64_t pool_size, pool_stride, scratch_size, scratch_stride;
    int transposed, raw, src64, dst64, bf16;
    float scale;
};

extern "C" aclError cce_launch_kda_verify(
    void *q, void *k, void *v, void *a, void *b, void *alog, void *bias,
    void *pool, void *src, void *scratch, void *dst, void *out, KdaConfig cfg, aclrtStream stream);
