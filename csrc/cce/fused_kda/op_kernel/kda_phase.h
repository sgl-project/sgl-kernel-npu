// KV-only BF16 R4 single-step pipeline. Each lane alternates between two
// UB banks. The V-only FP32 scratch and projections are common to both.
#pragma once

#ifdef SGL_KDA_LANE_R4
__simd_vf__ inline void pre_gate(
    __ubuf__ bfloat16_t *qkv, __ubuf__ float *a, __ubuf__ float *b,
    __ubuf__ float *bias, __ubuf__ float *alog, __ubuf__ float *q,
    float scale, float l2_eps, float lower, int bounded)
{
    vector_bool m = pset_b32(__cce_simd::PAT_ALL);
    vector_f32 q0, q1, k0, k1, g0, g1, beta;
    normalize(q0, q1, qkv, scale, l2_eps, m);
    normalize(k0, k1, qkv + D, 1.f, l2_eps, m);
    gates(g0, g1, beta, a, b, bias, alog, 1, lower, bounded, m);
    vsts(q0, q, 0, __cce_simd::NORM_B32, m);
    vsts(q1, q + 64, 0, __cce_simd::NORM_B32, m);
    vsts(k0, q + D, 0, __cce_simd::NORM_B32, m);
    vsts(k1, q + D + 64, 0, __cce_simd::NORM_B32, m);
    vsts(g0, q + 2 * D, 0, __cce_simd::NORM_B32, m);
    vsts(g1, q + 2 * D + 64, 0, __cce_simd::NORM_B32, m);
    vsts(beta, b, 0, __cce_simd::NORM_B32, m);
}


__simd_vf__ inline void first_rows(__ubuf__ bfloat16_t *src, __ubuf__ uint16_t *extra,
    __ubuf__ float *q, __ubuf__ float *state)
{
    vector_bool m = pset_b32(__cce_simd::PAT_ALL);
    constexpr int Bits = 4, Rows = 2;
    using T = bfloat16_t;
    vector_f32 x0, x1, y0, y1;
    vbr(x0, 0.f);
    vbr(x1, 0.f);
    vbr(y0, 0.f);
    vbr(y1, 0.f);
    for (int r = 0; r < PrefixRows; r += Rows) {
#ifdef SGL_KDA_PACKED_R4
        predict_pair(src + r * D, state + r * D, q + D + r, extra + r * 32, x0, x1, y0, y1, m);
#else
        vector_u32 word;
        vlds((vector_u16 &)word, extra + (r / Rows) * 64, 0, __cce_simd::UNPK_B16);
        predict_row<T, Bits, 0>(
            src + (r + 0) * D, state + (r + 0) * D, q + D + (r + 0), x0, x1, m, &word);
        predict_row<T, Bits, 2>(
            src + (r + 1) * D, state + (r + 1) * D, q + D + (r + 1), y0, y1, m, &word);
#endif
    }
    // Park the four partial sums in the unused last two rows. The next
    // VF restores them before overwriting those rows.
    vsts(x0, state + N - 64, 0, __cce_simd::NORM_B32, m);
    vsts(x1, state + N - 128, 0, __cce_simd::NORM_B32, m);
    vsts(y0, state + N - 192, 0, __cce_simd::NORM_B32, m);
    vsts(y1, state + N - 256, 0, __cce_simd::NORM_B32, m);
}

#endif

extern "C" __global__ [aicore] __vector__ void kda_phase_kernel(
    __gm__ bfloat16_t *qkv, __gm__ bfloat16_t *a, __gm__ bfloat16_t *beta, __gm__ bfloat16_t *z,
    __gm__ bfloat16_t *weight, __gm__ float *alog, __gm__ float *bias, __gm__ bfloat16_t *gamma,
    __gm__ bfloat16_t *history, __gm__ uint8_t *state, __gm__ void *ids,
    __gm__ uint8_t *residual, __gm__ bfloat16_t *out, FusedKdaConfig cfg
#ifdef SGL_KDA_PACKED_R4
    , __gm__ int32_t *narrow
#endif
    )
{
    constexpr int Bank = 88 * 1024;
    constexpr int Scratch = Bank * 2;
    static_assert(Scratch + 65536 + 4096 <= 248 * 1024);
    auto work = (__ubuf__ float *)get_imm(Scratch);
    auto keys = work + N;
    auto af = keys + 3 * D;
    auto bf = af + D;
    auto qu = (__ubuf__ bfloat16_t *)(bf + 64);
    auto raw = qu + 3 * D;
    const int p = cfg.heads * D;
    const int tasks = cfg.batch * cfg.heads, grid = get_block_num();
#ifdef SGL_KDA_LANE_R4
    const bool stream = cfg.batch == 1 && tasks == grid;
#endif
    int turn = 0;
    for (int task = get_block_idx(); task < tasks; task += grid, ++turn) {
        const auto ev = (turn & 1) ? EVENT_ID1 : EVENT_ID0;
        const auto aux = (turn & 1) ? EVENT_ID3 : EVENT_ID2;
        auto src = (__ubuf__ bfloat16_t *)get_imm((turn & 1) * Bank);
        auto next = src + N;
        auto side = (__ubuf__ uint8_t *)(next + N);
        auto hist = (__ubuf__ bfloat16_t *)(side + N / 2);
        auto wu = hist + 3 * Window;
        auto au = wu + 12 * D;
        auto bu = au + D;
        auto zu = bu + D;
        auto norm = zu + D;
        auto biasu = (__ubuf__ float *)(norm + D);
        auto alogu = biasu + D;
        auto ou = (__ubuf__ bfloat16_t *)(alogu + 64);
        static_assert(4 * N + N / 2 + (3 * Window + 19 * D + 128) * 2 <= Bank);
        const int b = task / cfg.heads, h = task % cfg.heads;
        const int64_t index = slot(ids, cfg.indices64, b);
        if (turn >= 2) wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
        if (index >= 0 && index < cfg.slots) {
            int has_policy = 0;
            auto cache = history + index * cfg.history_stride;
            auto checkpoint = state + (index * cfg.state_stride + int64_t(h) * N) * 2;
            auto code = residual + (index * cfg.heads + h) * (N / 2);
            // Flatten [time, Q/K/V, heads, D] into strided head slices.
            copy_gm_to_ubuf_align_v2(hist, cache + h * D,
                0, 9, D * 2, 0, 0, false, 0, p * 2, D * 2);
            copy_gm_to_ubuf_align_v2(hist + 9 * D, qkv + b * cfg.qkv_stride + h * D,
                0, 3, D * 2, 0, 0, false, 0, p * 2, D * 2);
            copy_gm_to_ubuf_align_v2(wu, weight + h * D,
                0, 12, D * 2, 0, 0, false, 0, p * 2, D * 2);
            copy_gm_to_ubuf_align_v2(au, a + b * cfg.a_stride + h * D,
                0, 1, D * 2, 0, 0, false, 0, 0, 0);
            copy_gm_to_ubuf_align_v2(bu, beta + b * cfg.beta_stride + h,
                0, 1, 2, 0, 0, false, 0, 0, 0);
            copy_gm_to_ubuf_align_v2(biasu, bias + h * D, 0, 1, D * 4, 0, 0, false, 0, 0, 0);
            copy_gm_to_ubuf_align_v2(alogu, alog + h, 0, 1, 4, 0, 0, false, 0, 0, 0);
#ifdef SGL_KDA_PACKED_R4
            // One int32 in the unused padding after A_log. Stage with the
            // gate parameters, so the scalar pipe never waits on slot data.
            if (narrow) {
                has_policy = 1;
                copy_gm_to_ubuf_align_v2((__ubuf__ int32_t *)(alogu + 8), narrow + index,
                    0, 1, 4, 0, 0, false, 0, 0, 0);
            }
#endif
            set_flag(PIPE_MTE2, PIPE_V, ev);
            set_flag(PIPE_MTE2, PIPE_MTE3, ev);
            copy_gm_to_ubuf_align_v2(zu, z + b * cfg.z_stride + h * D,
                0, 1, D * 2, 0, 0, false, 0, 0, 0);
            copy_gm_to_ubuf_align_v2(norm, gamma, 0, 1, D * 2, 0, 0, false, 0, 0, 0);
#ifdef SGL_KDA_LANE_R4
            if (stream) {
                constexpr int chunk = PrefixRows * D;
                copy_gm_to_ubuf_align_v2(side, code, 0, 1, N / 2, 0, 0, false, 0, 0, 0);
                copy_gm_to_ubuf_align_v2((__ubuf__ uint8_t *)src, checkpoint,
                    0, 1, chunk * 2, 0, 0, false, 0, 0, 0);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
                copy_gm_to_ubuf_align_v2((__ubuf__ uint8_t *)(src + chunk), checkpoint + chunk * 2,
                    0, 1, (N - chunk) * 2, 0, 0, false, 0, 0, 0);
            } else
#endif
            {
                copy_gm_to_ubuf_align_v2((__ubuf__ uint8_t *)src, checkpoint, 0, 1, N * 2, 0, 0, false, 0, 0, 0);
                copy_gm_to_ubuf_align_v2(side, code, 0, 1, N / 2, 0, 0, false, 0, 0, 0);
            }
            set_flag(PIPE_MTE2, PIPE_V, aux);
            wait_flag(PIPE_MTE2, PIPE_MTE3, ev);
            copy_ubuf_to_gm_align_v2(cache + h * D, hist + 3 * D,
                0, 9, D * 2, 0, p * 2, D * 2);
            wait_flag(PIPE_MTE2, PIPE_V, ev);
            conv_gate<true>(hist, wu, au, bu, qu, af, bf);
#ifdef SGL_KDA_LANE_R4
            if (stream) {
                pre_gate(qu, af, bf, biasu, alogu, keys, cfg.scale, cfg.l2_eps, cfg.lower_bound, cfg.lower_bound < 0.f);
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
                first_rows(src, (__ubuf__ uint16_t *)side, keys, work);
                wait_flag(PIPE_MTE2, PIPE_V, aux);
                kv_step<4, true>(qu, af, bf, biasu, alogu, work, src, next, keys, raw,
                                cfg.scale, cfg.l2_eps, cfg.lower_bound, cfg.lower_bound < 0.f, has_policy);
            } else
#endif
            {
                wait_flag(PIPE_MTE2, PIPE_V, aux);
                kv_step<4>(qu, af, bf, biasu, alogu, work, src, next, keys, raw,
                           cfg.scale, cfg.l2_eps, cfg.lower_bound, cfg.lower_bound < 0.f, has_policy);
            }
            set_flag(PIPE_V, PIPE_MTE3, ev);
            wait_flag(PIPE_V, PIPE_MTE3, ev);
            copy_ubuf_to_gm_align_v2(checkpoint, (__ubuf__ uint8_t *)next, 0, 1, N * 2, 0, 0, 0);
            copy_ubuf_to_gm_align_v2(code, side, 0, 1, N / 2, 0, 0, 0);
            gated_norm(raw, zu, norm, ou, cfg.rms_eps);
        } else {
            set_flag(PIPE_MTE2, PIPE_V, ev);
            wait_flag(PIPE_MTE2, PIPE_V, ev);
            clear_output(ou, 1);
        }
        set_flag(PIPE_V, PIPE_MTE3, aux);
        wait_flag(PIPE_V, PIPE_MTE3, aux);
        copy_ubuf_to_gm_align_v2(out + task * D, ou, 0, 1, D * 2, 0, 0, 0);
        if (task + 2 * grid < tasks) set_flag(PIPE_MTE3, PIPE_MTE2, ev);
    }
    pipe_barrier(PIPE_ALL);
}
