#pragma once
#include <acl/acl.h>
#include <stdint.h>

extern "C" aclError cce_launch_kv_fp4_fake_quant(
    const void *x,
    void *out,
    int64_t num_blocks,
    int is_fp16,
    aclrtStream stream);

extern "C" aclError cce_launch_kv_fp4_fake_quant_pair(
    const void *k,
    const void *v,
    void *out_k,
    void *out_v,
    int64_t num_blocks_k,
    int64_t num_blocks_v,
    int is_fp16,
    aclrtStream stream);
