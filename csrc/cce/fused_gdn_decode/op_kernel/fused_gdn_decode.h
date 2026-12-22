#pragma once

#include <acl/acl.h>
#include <cstdint>

extern "C" {

aclError cce_launch_fused_gdn_decode_rmsnorm(
    const void *qkvz,
    const void *ba,
    const void *conv_weights_t,
    const void *conv_bias,
    int bias_is_fp32,
    void *conv_states,
    void *ssm_states,
    int ssm_is_fp32,
    const void *cache_indices,
    int idx_is_i64,
    const void *a_log,
    int alog_is_bf16,
    const void *dt_bias,
    int dt_is_bf16,
    const void *norm_weight,
    int nw_is_fp32,
    int nw_per_head,
    int gate_is_sigmoid,
    void *out,
    int batch,
    int nk,
    int nv,
    int conv_win,
    float scale,
    float norm_eps,
    aclrtStream stream);

}  // extern "C"
