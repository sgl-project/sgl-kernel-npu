#pragma once
#include <acl/acl.h>
#include <cstdint>

struct FusedKdaConfig {
    int batch, heads, steps, bf16, transposed, verify, indices64, kv_snapshots;
    int64_t slots, scratch_slots, qkv_stride, a_stride, beta_stride, z_stride;
    int64_t history_stride, state_stride, scratch_stride;
    float scale, lower_bound, l2_eps, rms_eps;
};

extern "C" aclError cce_launch_fused_kda(
    void *qkv, void *a, void *beta, void *z, void *weight, void *alog, void *bias, void *gamma,
    void *history, void *state, void *ids, void *accepted, void *snapshots, void *dest,
    void *out, FusedKdaConfig cfg, aclrtStream stream);

struct KdaCommitConfig {
    int layers, batch, heads, steps, element;
    int64_t slots, scratch_slots;
    int64_t history_layer, history_slot, state_layer, state_slot, scratch_layer, scratch_slot;
};

extern "C" aclError cce_launch_kda_commit(
    void *history, void *state, void *snapshots, void *dst, void *src, void *last,
    KdaCommitConfig cfg, aclrtStream stream);
