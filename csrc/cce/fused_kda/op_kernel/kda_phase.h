// KV-only BF16 R4 single-step pipeline. Each lane alternates between two
// UB banks. The V-only FP32 scratch and projections are common to both.
#pragma once

extern "C" __global__ [aicore] __vector__ void kda_phase_kernel(
    __gm__ bfloat16_t *qkv, __gm__ bfloat16_t *a, __gm__ bfloat16_t *beta, __gm__ bfloat16_t *z,
    __gm__ bfloat16_t *weight, __gm__ float *alog, __gm__ float *bias, __gm__ bfloat16_t *gamma,
    __gm__ bfloat16_t *history, __gm__ uint8_t *state, __gm__ void *ids,
    __gm__ uint8_t *residual, __gm__ bfloat16_t *out, FusedKdaConfig cfg)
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
    const int p = cfg.heads * D, stride = 3 * p;
    const int tasks = cfg.batch * cfg.heads, grid = get_block_num();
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
            auto cache = history + index * cfg.history_stride;
            auto checkpoint = state + (index * cfg.state_stride + int64_t(h) * N) * 2;
            auto code = residual + (index * cfg.heads + h) * (N / 2);
            for (int g = 0; g < 3; ++g) {
                int c = g * p + h * D;
                copy_gm_to_ubuf_align_v2(hist + g * Window, cache + c,
                    0, 3, D * 2, 0, 0, false, 0, stride * 2, D * 2);
                copy_gm_to_ubuf_align_v2(hist + g * Window + 3 * D, qkv + b * cfg.qkv_stride + c,
                    0, 1, D * 2, 0, 0, false, 0, 0, 0);
                copy_gm_to_ubuf_align_v2(wu + g * 4 * D, weight + c,
                    0, 4, D * 2, 0, 0, false, 0, stride * 2, D * 2);
            }
            copy_gm_to_ubuf_align_v2(au, a + b * cfg.a_stride + h * D,
                0, 1, D * 2, 0, 0, false, 0, 0, 0);
            copy_gm_to_ubuf_align_v2(bu, beta + b * cfg.beta_stride + h,
                0, 1, 2, 0, 0, false, 0, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, ev);
            set_flag(PIPE_MTE2, PIPE_MTE3, ev);
            copy_gm_to_ubuf_align_v2(zu, z + b * cfg.z_stride + h * D,
                0, 1, D * 2, 0, 0, false, 0, 0, 0);
            copy_gm_to_ubuf_align_v2(norm, gamma, 0, 1, D * 2, 0, 0, false, 0, 0, 0);
            copy_gm_to_ubuf_align_v2(biasu, bias + h * D, 0, 1, D * 4, 0, 0, false, 0, 0, 0);
            copy_gm_to_ubuf_align_v2(alogu, alog + h, 0, 1, 4, 0, 0, false, 0, 0, 0);
            copy_gm_to_ubuf_align_v2((__ubuf__ uint8_t *)src, checkpoint, 0, 1, N * 2, 0, 0, false, 0, 0, 0);
            copy_gm_to_ubuf_align_v2(side, code, 0, 1, N / 2, 0, 0, false, 0, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, aux);
            wait_flag(PIPE_MTE2, PIPE_MTE3, ev);
            for (int g = 0; g < 3; ++g) {
                copy_ubuf_to_gm_align_v2(cache + g * p + h * D, hist + g * Window + D,
                    0, 3, D * 2, 0, stride * 2, D * 2);
            }
            wait_flag(PIPE_MTE2, PIPE_V, ev);
            conv_gate(hist, wu, au, bu, qu, af, bf);
            wait_flag(PIPE_MTE2, PIPE_V, aux);
            kv_step<4>(qu, af, bf, biasu, alogu, work, src, next, keys, raw,
                       cfg.scale, cfg.l2_eps, cfg.lower_bound, cfg.lower_bound < 0.f);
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
