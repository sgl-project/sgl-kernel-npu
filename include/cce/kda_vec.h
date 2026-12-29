#pragma once

namespace kda {
constexpr int D = 128;
constexpr int MaxSteps = 8;

__simd_callee__ inline void unpack(vector_f32 &x, __ubuf__ bfloat16_t *p, vector_bool m)
{
    vector_bf16 t;
    vlds(t, p, 0, __cce_simd::UNPK_B16);
    vcvt(x, t, m, __cce_simd::PART_EVEN);
}

__simd_callee__ inline void normalize(
    vector_f32 &x, vector_f32 &y, __ubuf__ bfloat16_t *p, float scale, float eps_value, vector_bool m)
{
    vector_f32 s, t, eps, factor;
    unpack(x, p, m);
    unpack(y, p + 64, m);
    vmul(s, x, x, m);
    vmula(s, y, y, m);
    vcadd(t, s, m);
    vbr(eps, eps_value);
    vbr(factor, scale);
    vadd(t, t, eps, m);
    vsqrt(t, t, m);
    vdiv(t, factor, t, m);
    vdup(t, t, m, __cce_simd::POS_LOWEST, __cce_simd::MODE_ZEROING);
    vmul(x, x, t, m);
    vmul(y, y, t, m);
}

__simd_callee__ inline void raw_decay(
    vector_f32 &x, vector_f32 neg_exp_a, __ubuf__ float *bias, vector_bool m)
{
    vector_f32 b, one, threshold, sp;
    vector_bool large;
    vlds(b, bias, 0, __cce_simd::NORM);
    vbr(one, 1.f);
    vbr(threshold, 20.f);
    vadd(x, x, b, m);
    vcmp_gt(large, x, threshold, m);
    vmin(sp, x, threshold, m);
    vexp(sp, sp, m);
    vadd(sp, sp, one, m);
    vln(sp, sp, m);
    vsel(sp, x, sp, large);
    vmul(x, neg_exp_a, sp, m);
}

__simd_vf__ inline void prepare_state(__ubuf__ float *dst, __ubuf__ float *kv, int rows, int zero, int pitch)
{
    vector_bool m = pset_b32(__cce_simd::PAT_ALL);
    vector_f32 x, y;
    if (zero) {
        vbr(x, 0.f);
        for (int r = 0; r < rows * 2; ++r) {
            vsts(x, dst + r * 64, 0, __cce_simd::NORM_B32, m);
        }
    } else {
        vector_s32 idx, stride;
        vci(idx, 0);
        vbr(stride, pitch);
        vmul(idx, idx, stride, m);
        for (int r = 0; r < rows; ++r) {
            vgather2((vector_s32 &)x, (__ubuf__ int32_t *)kv + r, (vector_u32 &)idx, m);
            vgather2((vector_s32 &)y, (__ubuf__ int32_t *)kv + 64 * (pitch) + r, (vector_u32 &)idx, m);
            vsts(x, dst + r * D, 0, __cce_simd::NORM_B32, m);
            vsts(y, dst + r * D + 64, 0, __cce_simd::NORM_B32, m);
        }
    }
}

__simd_callee__ inline void gates(
    vector_f32 &g0, vector_f32 &g1, vector_f32 &beta, __ubuf__ float *a, __ubuf__ float *b,
    __ubuf__ float *bias, __ubuf__ float *alog, int raw, float lower_bound, int bounded, vector_bool m)
{
    vlds(g0, a, 0, __cce_simd::NORM);
    vlds(g1, a + 64, 0, __cce_simd::NORM);
    vlds(beta, b, 0, __cce_simd::BRC_B32);
    if (raw) {
        vector_f32 neg, one, weight;
        vbr(neg, -1.f);
        vbr(one, 1.f);
        vlds(weight, alog, 0, __cce_simd::BRC_B32);
        vexp(weight, weight, m);
        vmul(weight, weight, neg, m);
        if (bounded) {
            vector_f32 db0, db1, bound;
            vbr(bound, lower_bound);
            vlds(db0, bias, 0, __cce_simd::NORM);
            vlds(db1, bias + 64, 0, __cce_simd::NORM);
            vadd(g0, g0, db0, m);
            vadd(g1, g1, db1, m);
            vmul(g0, g0, weight, m);
            vmul(g1, g1, weight, m);
            vexp(g0, g0, m);
            vexp(g1, g1, m);
            vadd(g0, g0, one, m);
            vadd(g1, g1, one, m);
            vdiv(g0, bound, g0, m);
            vdiv(g1, bound, g1, m);
        } else {
            raw_decay(g0, weight, bias, m);
            raw_decay(g1, weight, bias + 64, m);
        }
        vmul(beta, beta, neg, m);
        vexp(beta, beta, m);
        vadd(beta, beta, one, m);
        vdiv(beta, one, beta, m);
    }
    vexp(g0, g0, m);
    vexp(g1, g1, m);
}

__simd_callee__ inline void pack(__ubuf__ bfloat16_t *dst, vector_f32 x, vector_bool m)
{
    vector_bf16 b;
    vcvt(b, x, m, __cce_simd::ROUND_R, __cce_simd::RS_DISABLE, __cce_simd::PART_EVEN);
    vsts(b, dst, 0, __cce_simd::PK_B32, m);
}

template <typename T>
__simd_callee__ inline void load_row(vector_f32 &x, vector_f32 &y, __ubuf__ T *src, vector_bool m)
{
    if constexpr (sizeof(T) == 2) {
        unpack(x, src, m);
        unpack(y, src + 64, m);
    } else {
        vlds(x, src, 0, __cce_simd::NORM);
        vlds(y, src + 64, 0, __cce_simd::NORM);
    }
}

template <typename T>
__simd_callee__ inline void store_row(__ubuf__ T *dst, vector_f32 x, vector_f32 y, vector_bool m)
{
    if constexpr (sizeof(T) == 2) {
        pack(dst, x, m);
        pack(dst + 64, y, m);
    } else {
        vsts(x, dst, 0, __cce_simd::NORM_B32, m);
        vsts(y, dst + 64, 0, __cce_simd::NORM_B32, m);
    }
}

template <typename T>
__simd_callee__ inline void recurrence(
    __ubuf__ bfloat16_t *q, __ubuf__ bfloat16_t *k, __ubuf__ bfloat16_t *v,
    __ubuf__ float *a, __ubuf__ float *b, __ubuf__ float *bias, __ubuf__ float *alog,
    __ubuf__ T *state, __ubuf__ T *next, __ubuf__ float *values,
    __ubuf__ float *proj, __ubuf__ bfloat16_t *out, int rows, int row_offset, int raw, float scale, float norm_eps, float lower_bound, int bounded = 0)
{
    vector_bool m = pset_b32(__cce_simd::PAT_ALL);
    vector_bool first = pset_b32(__cce_simd::PAT_VL1);
    vector_f32 q0, q1, k0, k1, g0, g1, beta;
    normalize(q0, q1, q, scale, norm_eps, m);
    normalize(k0, k1, k, 1.f, norm_eps, m);
    gates(g0, g1, beta, a, b, bias, alog, raw, lower_bound, bounded, m);
    for (int i = 0; i < rows; i += 64) {
        vector_f32 val;
        unpack(val, v + i, m);
        vsts(val, values + i, 0, __cce_simd::NORM_B32, m);
    }
    mem_bar(__cce_simd::VST_VLD);
#pragma unroll 4
    for (int r = 0; r < rows; ++r) {
        vector_f32 x, y, dot, delta, value, output;
        load_row(x, y, state + r * D, m);
        vlds(value, values + row_offset + r, 0, __cce_simd::BRC_B32);
        vmul(x, x, g0, m);
        vmul(y, y, g1, m);
        vmul(dot, x, k0, m);
        vmula(dot, y, k1, m);
        vcadd(delta, dot, m);
        vsub(delta, value, delta, m);
        vmul(delta, delta, beta, m);
        vdup(delta, delta, m, __cce_simd::POS_LOWEST, __cce_simd::MODE_ZEROING);
        vmula(x, delta, k0, m);
        vmula(y, delta, k1, m);
        store_row(next + r * D, x, y, m);
        vmul(dot, x, q0, m);
        vmula(dot, y, q1, m);
        vcadd(output, dot, m);
        vsts(output, proj + r, 0, __cce_simd::ONEPT_B32, first);
    }
    mem_bar(__cce_simd::VST_VLD);
    for (int i = 0; i < rows; i += 64) {
        vector_f32 o;
        vector_bf16 packed;
        vlds(o, proj + i, 0, __cce_simd::NORM);
        vcvt(packed, o, m, __cce_simd::ROUND_R, __cce_simd::RS_DISABLE, __cce_simd::PART_EVEN);
        vsts(packed, out + i, 0, __cce_simd::PK_B32, m);
    }
}

[aicore] inline int64_t slot(__gm__ void *indices, int is64, int batch)
{
    return is64 ? ((__gm__ int64_t *)indices)[batch] : ((__gm__ int32_t *)indices)[batch];
}

__simd_vf__ inline void expand_state(
    __ubuf__ float *dst, __ubuf__ bfloat16_t *src, int chunks)
{
    vector_bool m = pset_b32(__cce_simd::PAT_ALL);
    for (int c = 0; c < chunks; ++c) {
        vector_f32 x;
        unpack(x, src + c * 64, m);
        vsts(x, dst + c * 64, 0, __cce_simd::NORM_B32, m);
    }
}

__simd_vf__ inline void compress_state(
    __ubuf__ bfloat16_t *dst, __ubuf__ float *src, int chunks)
{
    vector_bool m = pset_b32(__cce_simd::PAT_ALL);
    for (int c = 0; c < chunks; ++c) {
        vector_f32 x;
        vlds(x, src + c * 64, 0, __cce_simd::NORM);
        pack(dst + c * 64, x, m);
    }
}
}  // namespace kda
