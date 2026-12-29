#pragma once

namespace {
constexpr int D = 512;
constexpr int Row = 2 * D;

template <int ratio, int pitch = Row>
__simd_vf__ inline void pool_norm(
    __ubuf__ float *rows, __ubuf__ bfloat16_t *gamma, __ubuf__ bfloat16_t *out,
    int count, int valid, float eps)
{
    vector_bool m = pset_b32(__cce_simd::PAT_ALL);
    vector_f32 one, zero, inv, epsilon;
    vbr(one, 1.f);
    vbr(zero, 0.f);
    vbr(inv, 1.f / D);
    vbr(epsilon, eps);
    for (int g = 0; g < valid; ++g) {
        vector_f32 pooled[8], sum;
        vbr(sum, 0.f);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            auto p = rows + g * ratio * pitch + j * 64;
            vector_f32 x;
            vlds(x, p, 0, __cce_simd::NORM);
            if constexpr (ratio == 2) {
                vector_f32 y, a, b, mx, small, den;
                vector_bool a_larger;
                vlds(a, p + D, 0, __cce_simd::NORM);
                vlds(y, p + Row, 0, __cce_simd::NORM);
                vlds(b, p + Row + D, 0, __cce_simd::NORM);
                // One centered logit is exactly zero. Keep the smaller
                // probability as exp(min-max) / sum to avoid cancellation.
                vcmp_gt(a_larger, a, b, m);
                vmax(mx, a, b, m);
                vmin(small, a, b, m);
                vsub(small, small, mx, m);
                vexp(small, small, m);
                vadd(den, one, small, m);
                vdiv(den, one, den, m);
                vmul(small, small, den, m);
                vsel(a, den, small, a_larger);
                vsel(b, small, den, a_larger);
                vmul(x, x, a, m);
                vmula(x, y, b, m);
            }
            // The reference rounds pooled values before calculating RMS.
            vector_bf16 rounded;
            vcvt(rounded, x, m, __cce_simd::ROUND_R, __cce_simd::RS_DISABLE, __cce_simd::PART_EVEN);
            vcvt(pooled[j], rounded, m, __cce_simd::PART_EVEN);
            vmula(sum, pooled[j], pooled[j], m);
        }
        vector_f32 r;
        vcadd(r, sum, m);
        vmul(r, r, inv, m);
        vadd(r, r, epsilon, m);
        vsqrt(r, r, m);
        vdiv(r, one, r, m);
        vdup(r, r, m, __cce_simd::POS_LOWEST, __cce_simd::MODE_ZEROING);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            vector_bf16 w, y;
            vector_f32 f;
            vlds(w, gamma + j * 64, 0, __cce_simd::UNPK_B16);
            vcvt(f, w, m, __cce_simd::PART_EVEN);
            vmul(pooled[j], pooled[j], r, m);
            vmul(f, f, pooled[j], m);
            vcvt(y, f, m, __cce_simd::ROUND_R, __cce_simd::RS_DISABLE, __cce_simd::PART_EVEN);
            vsts(y, out + g * D + j * 64, 0, __cce_simd::PK_B32, m);
        }
    }
    for (int i = valid * 8; i < count * 8; ++i) {
        vector_bf16 pad;
        vcvt(pad, zero, m, __cce_simd::ROUND_R, __cce_simd::RS_DISABLE, __cce_simd::PART_EVEN);
        vsts(pad, out + i * 64, 0, __cce_simd::PK_B32, m);
    }
}
}  // namespace
