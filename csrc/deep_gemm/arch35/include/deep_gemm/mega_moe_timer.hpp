#pragma once

namespace AscendTimer {
// v8: AIV1 completion spans with full M-block/tile identities. v4 used per-issue slots.
constexpr int TIMER_PROTOCOL_VERSION = 8;
enum FixedTiming {
    KERNEL_TIMING_IDX,
    AIV_METADATA,
    AIC_METADATA_WAIT,
    AIC_END_SYNC,
    AIV_FINAL_CROSS_RANK_WAIT,
    AIV_OUTPUT_SYNC,
    AIV_FINAL_REDUCE_POLL,
    FIXED_TIMING_COUNT
};
enum DynamicTimingType {
    AIV_DISPATCH_WAIT,
    AIV_DISPATCH_BLOCK,
    AIV_DISPATCH_SYNC,
    AIV_GMM1_PROLOGUE_ISSUE,
    AIV_GMM2_PROLOGUE_ISSUE,
    AIC_GMM1_WAIT,
    AIC_GMM2_WAIT,
    AIC_GMM1_ISSUE,
    AIC_GMM2_ISSUE,
    AIC_SHARED_GMM1_ISSUE,
    AIC_SHARED_GMM2_ISSUE,
    AIV_SWIGLU_TILE,
    AIV_SHARED_SWIGLU_TILE,
    AIV_COMBINE_WAIT,
    AIV_SHARED_GMM2_WAIT,
    AIV_COMBINE_BLOCK,
    AIV_REDUCE_ISSUE,
    AIV1_SCHED_POLL,
    DYNAMIC_TYPE_COUNT_ENUM
};
// Per-lane, per-family capacity for tile/stage/row/chunk events. Keep actual
// counts on overflow so the host rejects partial traces (e.g. skewed routing).
constexpr int MAX_DYNAMIC_ITER = 8192;
constexpr int N_CORE_COUNT = 96;
constexpr int COUNTERS_PER_CORE =
    ((FIXED_TIMING_COUNT + DYNAMIC_TYPE_COUNT_ENUM * MAX_DYNAMIC_ITER) * 2 + 15) / 16 * 16;
constexpr int N_TIMING_COUNTER = COUNTERS_PER_CORE * N_CORE_COUNT;
constexpr int DYNAMIC_ITER_PER_CORE = (DYNAMIC_TYPE_COUNT_ENUM + 15) / 16 * 16;
constexpr int N_TIMING_COUNT_END = N_TIMING_COUNTER + N_CORE_COUNT * DYNAMIC_ITER_PER_CORE;
constexpr int MAX_TAGGED_ITER = 256;
constexpr int TAG_FAMILY_COUNT = 3;
constexpr int TAGS_PER_CORE = TAG_FAMILY_COUNT * MAX_TAGGED_ITER;
constexpr int WORK_TAG_BASE = N_TIMING_COUNT_END + N_CORE_COUNT * TAGS_PER_CORE;
constexpr int WORK_TAGS_PER_CORE = 4 * MAX_DYNAMIC_ITER;
constexpr int TOTAL_BUFFER_SIZE = WORK_TAG_BASE + (N_CORE_COUNT / 3) * WORK_TAGS_PER_CORE;
constexpr int VERSION_OFFSET = COUNTERS_PER_CORE - 1;
static_assert(VERSION_OFFSET >= (FIXED_TIMING_COUNT + DYNAMIC_TYPE_COUNT_ENUM * MAX_DYNAMIC_ITER) * 2);
}  // namespace AscendTimer
