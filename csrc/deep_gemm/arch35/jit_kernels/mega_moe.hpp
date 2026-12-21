#pragma once

#include <torch/types.h>
#include <algorithm>
#include <bit>
#include <functional>
#include <optional>

#include <deep_gemm/layout/mega_moe.hpp>
#include <deep_gemm/mega_moe_timer.hpp>

#include "../jit/jit.hpp"
#include "../utils/math.hpp"

namespace deep_gemm {

struct MegaMoEArgs {
    const mega_moe::layout::Workspace &workspace;

    mega_moe::layout::SymBuffer sym_buffer;
    const torch::Tensor &y;
    int32_t *cumulative_local_expert_recv_stats;
    mega_moe::layout::Weights weights;
    uint32_t num_tokens;
    float activation_clamp;
    void *rms_weight;
    float rms_eps;
    std::optional<bool> low_latency;
    int64_t *timer;
    std::function<void()> before_launch;
    std::optional<float> shared_routed_post_scale;
    std::optional<int> num_ai_cores;
};

static int resolve_mega_moe_num_ai_cores(const MegaMoEArgs &args, bool low_latency)
{
    const auto &config = args.workspace.config;
    const int available = std::min<int>(runtime->get_num_sms(), kNumAICores);
    if (config.pod_union_sync != mega_moe::layout::PodUnionSync::kOff) {
        DJ_HOST_ASSERT(available == kNumAICores and args.num_ai_cores.value_or(available) == available,
                       "POD MegaMoE requires {} AI cores", kNumAICores);
        return available;
    }

    // On 28-core devices, a smaller low-latency launch reduces dispatch/Combine contention.
    // Keep the choice independent of local row count, EP size and routing order.
    constexpr int kLowLatencyCoresOn28 = 20;
    const int default_cores = available == 28 and low_latency ? kLowLatencyCoresOn28 : available;
    const int selected = args.num_ai_cores.value_or(default_cores);
    DJ_HOST_ASSERT(selected > 0 and selected <= available and selected % kNumLocalityDomains == 0,
                   "num_ai_cores must be a positive even integer at most {}", available);
    return selected;
}

static void launch_mega_moe(const MegaMoEArgs &args)
{
    const auto &workspace = args.workspace;
    const auto &config = workspace.config;
    const auto num_local_experts = config.num_experts / config.num_ranks;
    bool is_low_latency = false;
    if (args.low_latency.has_value()) {
        is_low_latency = args.low_latency.value();
        if (is_low_latency) DJ_HOST_ASSERT(args.num_tokens <= mega_moe::layout::kNumFastSrcSlotsPerExpert);
    } else {
        // Derive a cross-rank-consistent default from registered capacity.
        const auto num_expected_m_blocks =
            num_local_experts * ceil_div(uint64_t{config.num_max_tokens_per_rank} * config.num_topk,
                                         uint64_t{num_local_experts} * mega_moe::layout::BLOCK_M);
        is_low_latency = num_local_experts <= mega_moe::layout::kNumCompletionMBlocks and
                         num_expected_m_blocks <= mega_moe::layout::kNumCompletionMBlocks;
    }
    const bool interleave_nz = is_low_latency and args.num_tokens <= 32;
    const int num_ai_cores = resolve_mega_moe_num_ai_cores(args, is_low_latency);
    // Keep the exact scale bits in the JIT key. An explicit 1.0 still enables post-scaling.
    const auto code = std::format(
        R"(
#if {}
#define DG_SHARED_POST_SCALE_BITS {}u
#endif
#include <deep_gemm/mega_moe.hpp>

static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&deep_gemm::mega_moe::mega_moe_impl<{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}>);
}}

)",
        static_cast<int>(args.shared_routed_post_scale.has_value()),
        std::bit_cast<uint32_t>(args.shared_routed_post_scale.value_or(1.0f)), config.num_ranks, config.num_experts,
        config.num_shared_experts, config.num_max_tokens_per_rank, config.num_topk, config.hidden,
        config.intermediate_hidden, is_low_latency, workspace.num_max_progress_blocks,
        args.y.scalar_type() == torch::kFloat32 ? "float" : "bfloat16_t", args.rms_weight != nullptr,
        args.timer != nullptr, static_cast<uint32_t>(config.pod_union_sync), interleave_nz, num_ai_cores,
        workspace.combine_geometry.topk, workspace.combine_geometry.tokens, workspace.combine_geometry.hidden);
    deep_jit::ascend::CompilerOptions options;
    if (runtime->get_dry_run()) {
        jit->compile_without_load("mega_moe", code, options);
        return;
    }
    const auto kernel = jit->compile("mega_moe", code, options);

    // Keep clock alignment adjacent to the launch, outside JIT compilation.
    if (args.before_launch) args.before_launch();
    const auto stream = get_current_npu_stream();
    jit->launch(kernel, {.stream = stream, .num_blocks = num_ai_cores}, args.y.data_ptr(),
                args.cumulative_local_expert_recv_stats, args.weights, args.num_tokens, args.activation_clamp,
                args.sym_buffer, args.rms_weight, args.rms_eps, args.timer);
}

}  // namespace deep_gemm
