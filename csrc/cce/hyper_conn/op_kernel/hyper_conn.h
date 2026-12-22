#pragma once
#include <acl/acl.h>
#include <stdint.h>

extern "C" uint32_t cce_hyper_conn_aiv_cores();

extern "C" aclError cce_launch_grouped_gemma_rmsnorm(
    const void *x,
    const void *weight,
    void *out,
    int64_t num_groups,
    int64_t weight_groups,
    int group_size,
    float eps,
    aclrtStream stream);

extern "C" aclError cce_launch_hc_combine(
    const void *block,
    const void *residual,
    const void *normed,
    const void *weight,
    const void *norm_weight,
    const void *precomputed_gates,
    int gates_is_fp32,
    void *out,
    void *out_normed,
    int rows,
    int hc,
    int hs,
    float norm_eps,
    aclrtStream stream);

extern "C" aclError cce_launch_hc_mix_decode(
    const void *x,
    const void *down,
    const void *up,
    void *partial_buf,
    void *out,
    int rows,
    int hc,
    int hs,
    int lowrank,
    int split_k,
    aclrtStream stream);

extern "C" aclError cce_launch_hc_silu_scaled(
    const void *low,
    void *out,
    int64_t numel,
    float inv_hc,
    aclrtStream stream);

extern "C" aclError cce_launch_hc_branch_mix(
    const void *x,
    const void *gate_logits,
    void *out,
    int rows,
    int hc,
    int hs,
    aclrtStream stream);
