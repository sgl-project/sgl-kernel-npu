#pragma once

#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include <c10/core/DeviceGuard.h>
#include <pybind11/functional.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/torch.h>

#include <deep_gemm/layout/mega_moe.hpp>

#include "../backends/hccl.hpp"
#include "../jit/jit.hpp"
#include "../jit_kernels/mega_moe.hpp"

namespace deep_gemm::mega_moe {

namespace py = pybind11;

static layout::Workspace get_workspace(uint32_t num_ranks, uint32_t num_experts, uint32_t num_max_tokens_per_rank,
                                       uint32_t num_topk, uint32_t hidden, uint32_t intermediate_hidden,
                                       uint32_t num_shared_experts, uint32_t pod_union_sync)
{
    DJ_HOST_ASSERT(num_ranks > 0 and num_ranks < 256);
    const auto union_sync = static_cast<layout::PodUnionSync>(pod_union_sync);
    DJ_HOST_ASSERT(union_sync == layout::PodUnionSync::kOff or union_sync == layout::PodUnionSync::kV2 or
                       union_sync == layout::PodUnionSync::kV3 or union_sync == layout::PodUnionSync::kV4 or
                       union_sync == layout::PodUnionSync::kV5,
                   "Invalid POD Union sync mode {}", pod_union_sync);
    DJ_HOST_ASSERT(union_sync == layout::PodUnionSync::kOff or layout::supports_pod_union(num_ranks),
                   "POD Union phases require EP32 or EP64");
    DJ_HOST_ASSERT(num_experts > 0 and num_experts % num_ranks == 0);
    DJ_HOST_ASSERT(num_experts <= layout::kNumMaxExperts and num_experts / num_ranks <= layout::kNumMaxLocalExperts);
    DJ_HOST_ASSERT(num_max_tokens_per_rank > 0);
    DJ_HOST_ASSERT(num_topk > 0 and num_topk <= 32);
    DJ_HOST_ASSERT(num_shared_experts <= 2);
    DJ_HOST_ASSERT(hidden > 0 and hidden % (layout::BLOCK_N * kNumLocalityDomains) == 0);
    DJ_HOST_ASSERT(intermediate_hidden >= 512 and intermediate_hidden % layout::BLOCK_N == 0);
    DJ_HOST_ASSERT(static_cast<uint64_t>(num_ranks) * num_max_tokens_per_rank * num_topk < layout::kCountArrivalBit);
    return layout::Workspace{{num_ranks, num_experts, num_shared_experts, num_max_tokens_per_rank, num_topk, hidden,
                              intermediate_hidden, union_sync}};
}

// The root Tensor owns the HCCL lease and peer offsets; data views borrow its memory
struct SymmBuffer {
    torch::Tensor buffer;
    torch::Tensor buffer_offsets;
    std::vector<int64_t> buffer_ptrs;
    std::shared_ptr<HCCLSymmetricBuffer> allocation;
    torch::Tensor combine_urma_rows;

    SymmBuffer(uint32_t rank_idx, uint32_t num_ranks, const std::string &hccl_group_name, int64_t num_bytes)
    {
        DJ_HOST_ASSERT(num_bytes > 0 and num_ranks > 0 and rank_idx < num_ranks);
        allocation = HCCLSymmetricBuffer::acquire(hccl_group_name, rank_idx, num_ranks, num_bytes);
        int32_t device_idx;
        DJ_ACL_CHECK(aclrtGetDevice(&device_idx));
        const c10::Device device(c10::DeviceType::PrivateUse1, device_idx);
        buffer_ptrs.assign(allocation->peer_ptrs.begin(), allocation->peer_ptrs.end());
        buffer_offsets = torch::tensor(buffer_ptrs, torch::TensorOptions().dtype(torch::kInt64))
                             .sub_(buffer_ptrs[rank_idx])
                             .to(device);
        buffer = torch::from_blob(
            allocation->buffer, {num_bytes},
            [lease = allocation, device, offsets = buffer_offsets](void *) {
                // Wait for device work before the last owner returns the lease to the pool
                const c10::DeviceGuard guard(device);
                DJ_ACL_CHECK(aclrtSynchronizeDevice());
            },
            torch::TensorOptions().dtype(torch::kInt8).device(device));
    }

    torch::Tensor prepare_combine_urma(const std::vector<uint32_t> &rank_hosts)
    {
        const auto num_ranks = static_cast<uint32_t>(buffer_ptrs.size());
        DJ_HOST_ASSERT(layout::supports_combine_urma(num_ranks), "Combine URMA does not support EP{}", num_ranks);
        DJ_HOST_ASSERT((num_ranks == 8 and rank_hosts.empty()) or rank_hosts.size() == num_ranks,
                       "EP{} Combine URMA requires one host ID per rank", num_ranks);
        const c10::DeviceGuard guard(buffer.device());
        allocation->init_urma(kNumAICores, rank_hosts);
        if (!combine_urma_rows.defined()) {
            combine_urma_rows = torch::empty({kNumAICores}, buffer.options().dtype(torch::kInt32));
        }
        return combine_urma_rows;
    }

    layout::Workspace get_workspace(layout::Config config)
    {
        DJ_HOST_ASSERT(num_max_progress_blocks == 0 or pod_union_sync == config.pod_union_sync,
                       "POD Union 4x4 mode must match the registered buffer layout");
        const layout::Workspace workspace{config, num_max_progress_blocks, combine_geometry};
        const layout::CombineGeometry requested{config.num_topk, config.num_max_tokens_per_rank, config.hidden};
        DJ_HOST_ASSERT(requested.bank_elems() <= workspace.combine_bank_elems,
                       "The view requires a larger Combine bank than its base reserves");
        DJ_HOST_ASSERT(workspace.num_max_progress_blocks >= config.get_num_max_progress_blocks(),
                       "The view requires more progress blocks than its base reserves");
        DJ_HOST_ASSERT(buffer.nbytes() >= workspace.num_aligned_bytes);
        combine_geometry = workspace.combine_geometry;
        num_max_progress_blocks = workspace.num_max_progress_blocks;
        pod_union_sync = config.pod_union_sync;
        return workspace;
    }

    bool has_layout() const
    {
        return num_max_progress_blocks != 0;
    }

private:
    layout::CombineGeometry combine_geometry{};
    uint32_t num_max_progress_blocks = 0;
    layout::PodUnionSync pod_union_sync = layout::PodUnionSync::kOff;
};

static torch::Tensor slice_buffer(const torch::Tensor &buffer, uint64_t offset, torch::IntArrayRef shape,
                                  torch::ScalarType dtype)
{
    const auto num_bytes = c10::multiply_integers(shape) * c10::elementSize(dtype);
    DJ_HOST_ASSERT(offset <= buffer.nbytes() and num_bytes <= buffer.nbytes() - offset);
    return torch::from_blob(static_cast<uint8_t *>(buffer.data_ptr()) + offset, shape, buffer.options().dtype(dtype));
}

static auto get_symm_buffer_size_for_mega_moe(uint32_t num_ranks, uint32_t num_experts,
                                              uint32_t num_max_tokens_per_rank, uint32_t num_topk, uint32_t hidden,
                                              uint32_t intermediate_hidden, const std::string &mma_type,
                                              const std::string &activation, uint32_t num_shared_experts = 0,
                                              uint32_t pod_union_sync = 0)
{
    DJ_HOST_ASSERT(mma_type == "fp8xfp4" and activation == "swiglu");
    const auto workspace = get_workspace(num_ranks, num_experts, num_max_tokens_per_rank, num_topk, hidden,
                                         intermediate_hidden, num_shared_experts, pod_union_sync);
    auto slice_input_buffers = [config = workspace.config](SymmBuffer &handle) {
        const bool initialize_banks = !handle.has_layout();
        const auto workspace = handle.get_workspace(config);
        const auto &buffer = handle.buffer;
        DJ_HOST_ASSERT(buffer.dim() == 1 and buffer.scalar_type() == torch::kInt8 and buffer.is_contiguous());
        const int64_t num_tokens = config.num_max_tokens_per_rank;
        const int64_t hidden = config.hidden, intermediate_hidden = config.intermediate_hidden;
        const int64_t num_ring_tokens = config.num_ring_rows;
        const int64_t shared_intermediate_hidden = config.shared_intermediate_hidden;
        auto x = slice_buffer(buffer, workspace.input.acts.data.offset, {num_tokens, hidden}, torch::kFloat8_e4m3fn);
        auto x_sf = slice_buffer(buffer, workspace.input.acts.sf.offset, {num_tokens, config.num_input_sf_pairs},
                                 torch::kInt16);
        auto topk_idx =
            slice_buffer(buffer, workspace.input.topk_idx.offset, {num_tokens, config.num_topk}, torch::kInt64);
        auto topk_weights =
            slice_buffer(buffer, workspace.input.topk_weights.offset, {num_tokens, config.num_topk}, torch::kFloat32);

        auto shared_l1_acts_sf = config.num_shared_experts > 0 ? x_sf : torch::Tensor();
        auto shared_l2_acts = config.num_shared_experts > 0
                                  ? slice_buffer(buffer, workspace.shared_l2_acts.data.offset,
                                                 {num_tokens, shared_intermediate_hidden}, torch::kFloat8_e4m3fn)
                                  : torch::Tensor();
        // Linear2 SFs are physical storage: [M-block, K-pair, M] with fixed BLOCK_M
        auto shared_l2_acts_sf =
            config.num_shared_experts > 0
                ? slice_buffer(buffer, workspace.shared_l2_acts.sf.offset,
                               {config.num_padded_shared_rows * (shared_intermediate_hidden / MX_SF_DIVISOR)},
                               torch::kInt16)
                : torch::Tensor();
        auto l1_acts = slice_buffer(buffer, workspace.routed.l1_acts.data.offset, {num_ring_tokens, hidden},
                                    torch::kFloat8_e4m3fn);
        auto l1_acts_sf = slice_buffer(buffer, workspace.routed.l1_acts.sf.offset,
                                       {num_ring_tokens, config.num_input_sf_pairs}, torch::kInt16);
        auto l2_acts = slice_buffer(buffer, workspace.routed.l2_acts.data.offset,
                                    {num_ring_tokens, intermediate_hidden}, torch::kFloat8_e4m3fn);
        auto l2_acts_sf = slice_buffer(buffer, workspace.routed.l2_acts.sf.offset,
                                       {num_ring_tokens * (intermediate_hidden / MX_SF_DIVISOR)}, torch::kInt16);
        auto expert_recv_count = slice_buffer(buffer, workspace.expert_recv_stats.offset,
                                              {config.num_ranks, config.num_experts / config.num_ranks}, torch::kInt32);
        // Only the root allocation initializes the sentinel banks, before the EP barrier.
        if (initialize_banks) {
            slice_buffer(buffer, workspace.combine_input.offset,
                         {static_cast<int64_t>(2 * workspace.combine_bank_elems * sizeof(uint16_t))}, torch::kInt8)
                .fill_(-1);
        }
        return std::make_tuple(x, x_sf, topk_idx, topk_weights, x, shared_l1_acts_sf, shared_l2_acts, shared_l2_acts_sf,
                               l1_acts, l1_acts_sf, l2_acts, l2_acts_sf, expert_recv_count);
    };
    return std::make_tuple(workspace.num_aligned_bytes, std::function(slice_input_buffers));
}

static layout::LinearWeights check_weights(const c10::Device &device,
                                           const std::tuple<torch::Tensor, torch::Tensor> &weights_tuple,
                                           uint32_t num_n_blocks, uint32_t num_k, uint32_t num_experts_per_rank = 0)
{
    const auto &[weights, weights_sf] = weights_tuple;
    const bool is_shared = num_experts_per_rank == 0;
    DJ_HOST_ASSERT(weights.scalar_type() == (is_shared ? torch::kFloat8_e4m3fn : torch::kInt8) and
                   weights.is_contiguous());
    DJ_HOST_ASSERT(weights_sf.scalar_type() == torch::kInt16 and weights_sf.is_contiguous());
    TORCH_CHECK(weights.device() == device and weights_sf.device() == device, "MegaMoE weights and scales must be on ",
                device, ", got ", weights.device(), " and ", weights_sf.device());
    // Shared weights omit the expert dimension and store unpacked FP8 data
    const int64_t weight_shape[]{num_experts_per_rank, num_n_blocks, layout::BLOCK_N, num_k / (is_shared ? 1 : 2)};
    const int64_t sf_shape[]{num_experts_per_rank, num_n_blocks, num_k / MX_SF_DIVISOR, layout::BLOCK_N};
    DJ_HOST_ASSERT(weights.sizes() == torch::IntArrayRef(weight_shape + is_shared, 4 - is_shared));
    DJ_HOST_ASSERT(weights_sf.sizes() == torch::IntArrayRef(sf_shape + is_shared, 4 - is_shared));
    return {static_cast<const uint8_t *>(weights.data_ptr()), static_cast<const int16_t *>(weights_sf.data_ptr())};
}

static void fp8_fp4_mega_moe(const torch::Tensor &y, const std::tuple<torch::Tensor, torch::Tensor> &l1_weights_tuple,
                             const std::tuple<torch::Tensor, torch::Tensor> &l2_weights_tuple,
                             const std::optional<std::tuple<torch::Tensor, torch::Tensor>> &shared_l1_weights_tuple_opt,
                             const std::optional<std::tuple<torch::Tensor, torch::Tensor>> &shared_l2_weights_tuple_opt,
                             const std::optional<torch::Tensor> &cumulative_local_expert_recv_stats, SymmBuffer &handle,
                             const std::vector<int64_t> &sym_buffer_ptrs, const int &rank_idx,
                             const int &num_max_tokens_per_rank, const int &num_experts, const int &num_topk,
                             const int &hidden, const int &intermediate_hidden, const int &num_shared_experts,
                             const std::tuple<int, int, int> &recipe, const std::string &activation,
                             const std::optional<float> &activation_clamp_opt, const bool &fast_math,
                             const std::optional<torch::Tensor> &rms_weight, const std::optional<float> &rms_eps,
                             const std::optional<bool> &low_latency, const std::optional<torch::Tensor> &timer,
                             bool combine_urma, uint32_t pod_union_sync, const std::function<void()> &before_launch,
                             const std::optional<float> &shared_routed_post_scale,
                             const std::optional<int> &num_ai_cores)
{
    if (shared_routed_post_scale) {
        // The slot mask must also have room for the shared row.
        DJ_HOST_ASSERT(num_topk < std::numeric_limits<uint32_t>::digits, "shared Combine needs a free mask bit");
        DJ_HOST_ASSERT(num_shared_experts > 0 and std::isfinite(*shared_routed_post_scale) and not rms_weight,
                       "shared_routed_post_scale requires shared experts, a finite scale, and no RMSNorm");
    }
    const auto [rm, rn, rk] = recipe;
    DJ_HOST_ASSERT(rm == 1 and rn == 1 and rk == 32);
    DJ_HOST_ASSERT(activation == "swiglu" and fast_math);
    DJ_HOST_ASSERT(num_max_tokens_per_rank > 0 and num_experts > 0 and num_topk > 0);
    DJ_HOST_ASSERT(hidden > 0 and intermediate_hidden > 0 and num_shared_experts >= 0);
    const auto num_ranks = static_cast<uint32_t>(sym_buffer_ptrs.size());
    DJ_HOST_ASSERT(pod_union_sync == 0 or low_latency.value_or(false),
                   "POD Union 4x4 requires explicit low_latency=True (rank={})", rank_idx);
    // Use the registered layout dimensions, then validate tensors against them
    const auto workspace =
        handle.get_workspace(get_workspace(num_ranks, num_experts, num_max_tokens_per_rank, num_topk, hidden,
                                           intermediate_hidden, num_shared_experts, pod_union_sync)
                                 .config);
    const auto &sym_buffer = handle.buffer;
    DJ_HOST_ASSERT(y.dim() == 2 and y.size(0) <= num_max_tokens_per_rank and y.size(1) == hidden);
    DJ_HOST_ASSERT(shared_l1_weights_tuple_opt.has_value() == (num_shared_experts > 0) and
                   shared_l2_weights_tuple_opt.has_value() == (num_shared_experts > 0));
    const auto num_tokens = static_cast<uint32_t>(y.size(0));
    DJ_HOST_ASSERT(!combine_urma or (layout::supports_combine_urma(num_ranks) and low_latency.value_or(false) and
                                     handle.combine_urma_rows.defined()),
                   "Combine URMA requires prepared EP8/16/32/64 channels and explicit low_latency=True (rank={})",
                   rank_idx);

    // Registered allocations must remain valid until completion
    DJ_HOST_ASSERT(rank_idx >= 0 and rank_idx < num_ranks);
    DJ_HOST_ASSERT(sym_buffer.dim() == 1 and sym_buffer.scalar_type() == torch::kInt8 and sym_buffer.is_contiguous());
    DJ_HOST_ASSERT(sym_buffer.nbytes() >= workspace.num_aligned_bytes);
    DJ_HOST_ASSERT(sym_buffer.device() == y.device());
    DJ_HOST_ASSERT(sym_buffer_ptrs == handle.buffer_ptrs and
                   sym_buffer_ptrs[rank_idx] == reinterpret_cast<int64_t>(sym_buffer.data_ptr()));
    DJ_HOST_ASSERT((y.scalar_type() == torch::kBFloat16 or y.scalar_type() == torch::kFloat32) and y.is_contiguous());
    DJ_HOST_ASSERT(y.device().type() == c10::DeviceType::PrivateUse1);

    if (timer.has_value()) {
        TORCH_CHECK(timer->dim() == 1 and timer->scalar_type() == torch::kInt64 and
                        timer->numel() == AscendTimer::TOTAL_BUFFER_SIZE and timer->is_contiguous() and
                        timer->device() == y.device() and reinterpret_cast<uintptr_t>(timer->data_ptr()) % 128 == 0,
                    "MegaMoE timer requires an aligned contiguous int64 buffer of ", AscendTimer::TOTAL_BUFFER_SIZE,
                    " elements on ", y.device(), " (rank=", rank_idx,
                    ", protocol=", AscendTimer::TIMER_PROTOCOL_VERSION,
                    "); see mega_moe_timer.hpp for the timer layout");
    }

    if (rms_weight.has_value()) {
        DJ_HOST_ASSERT(rms_weight->dim() == 1 and rms_weight->size(0) == hidden);
        DJ_HOST_ASSERT(rms_weight->scalar_type() == y.scalar_type() and rms_weight->is_contiguous());
        DJ_HOST_ASSERT(rms_weight->device() == y.device());
        DJ_HOST_ASSERT(rms_eps.has_value() and std::isfinite(rms_eps.value()) and rms_eps.value() > 0);
    }

    // Check stats counter
    const uint32_t num_experts_per_rank = num_experts / num_ranks;
    if (cumulative_local_expert_recv_stats.has_value()) {
        DJ_HOST_ASSERT(cumulative_local_expert_recv_stats->scalar_type() == torch::kInt32);
        DJ_HOST_ASSERT(cumulative_local_expert_recv_stats->numel() == num_experts_per_rank);
        DJ_HOST_ASSERT(cumulative_local_expert_recv_stats->is_contiguous());
        DJ_HOST_ASSERT(cumulative_local_expert_recv_stats->device() == y.device());
    }

    // Each gate/up block holds both projections. Shared weights omit the expert dimension.
    const auto device = y.device();
    const auto gate_up_block = layout::BLOCK_N / 2;
    const auto l1 =
        check_weights(device, l1_weights_tuple, intermediate_hidden / gate_up_block, hidden, num_experts_per_rank);
    const auto l2 =
        check_weights(device, l2_weights_tuple, hidden / layout::BLOCK_N, intermediate_hidden, num_experts_per_rank);
    layout::LinearWeights shared_l1{}, shared_l2{};
    if (num_shared_experts > 0) {
        const auto shared_hidden = workspace.config.shared_intermediate_hidden;
        shared_l1 = check_weights(device, *shared_l1_weights_tuple_opt, shared_hidden / gate_up_block, hidden);
        shared_l2 = check_weights(device, *shared_l2_weights_tuple_opt, hidden / layout::BLOCK_N, shared_hidden);
    }
    const auto activation_clamp = activation_clamp_opt.value_or(std::numeric_limits<float>::infinity());
    DJ_HOST_ASSERT(activation_clamp >= 0);
    // DeepJIT resolves the current stream on the active device.
    const c10::DeviceGuard guard(device);
    launch_mega_moe({
        .workspace = workspace,
        .sym_buffer = {sym_buffer_ptrs[rank_idx], static_cast<uint32_t>(rank_idx),
                       handle.buffer_offsets.data_ptr<int64_t>()},
        .y = y,
        .cumulative_local_expert_recv_stats = cumulative_local_expert_recv_stats.has_value()
                                                  ? cumulative_local_expert_recv_stats->data_ptr<int32_t>()
                                                  : nullptr,
        .weights = {l1, l2, shared_l1, shared_l2},
        .num_tokens = num_tokens,
        .activation_clamp = static_cast<float>(c10::BFloat16(activation_clamp)),
        .rms_weight = rms_weight.has_value() ? rms_weight->data_ptr() : nullptr,
        .rms_eps = rms_eps.value_or(0.0f),
        .low_latency = low_latency,
        .timer = timer.has_value() ? timer->data_ptr<int64_t>() : nullptr,
        .urma_channels = combine_urma ? handle.allocation->urma->device_channels : nullptr,
        .urma_rows = combine_urma ? handle.combine_urma_rows.data_ptr<int32_t>() : nullptr,
        .before_launch = before_launch,
        .shared_routed_post_scale = shared_routed_post_scale,
        .num_ai_cores = num_ai_cores,
    });
}

static void register_apis(py::module_ &m)
{
    m.attr("_mega_moe_block_n") = layout::BLOCK_N;
    py::class_<SymmBuffer>(m, "SymmBuffer")
        .def(py::init<uint32_t, uint32_t, const std::string &, int64_t>(), py::arg("rank_idx"), py::arg("num_ranks"),
             py::arg("hccl_group_name"), py::arg("num_bytes"))
        .def_readonly("buffer", &SymmBuffer::buffer)
        .def("prepare_combine_urma", &SymmBuffer::prepare_combine_urma, py::arg("rank_hosts") = std::vector<uint32_t>{})
        .def_readonly("buffer_ptrs", &SymmBuffer::buffer_ptrs);
    m.def("get_symm_buffer_size_for_mega_moe", &get_symm_buffer_size_for_mega_moe, py::arg("num_ranks"),
          py::arg("num_experts"), py::arg("num_max_tokens_per_rank"), py::arg("num_topk"), py::arg("hidden"),
          py::arg("intermediate_hidden"), py::arg("mma_type"), py::arg("activation"), py::arg("num_shared_experts") = 0,
          py::arg("pod_union_sync") = 0);
    m.def("fp8_fp4_mega_moe", &fp8_fp4_mega_moe, py::arg("y"), py::arg("l1_weights_tuple"), py::arg("l2_weights_tuple"),
          py::arg("shared_l1_weights_tuple_opt"), py::arg("shared_l2_weights_tuple_opt"),
          py::arg("cumulative_local_expert_recv_stats"), py::arg("sym_buffer"), py::arg("sym_buffer_ptrs"),
          py::arg("rank_idx"), py::arg("num_max_tokens_per_rank"), py::arg("num_experts"), py::arg("num_topk"),
          py::arg("hidden"), py::arg("intermediate_hidden"), py::arg("num_shared_experts"), py::arg("recipe"),
          py::arg("activation"), py::arg("activation_clamp_opt"), py::arg("fast_math"),
          py::arg("rms_weight") = py::none(), py::arg("rms_eps") = py::none(), py::arg("low_latency") = py::none(),
          py::arg("timer") = py::none(), py::arg("combine_urma") = false, py::arg("pod_union_sync") = 0,
          py::arg("before_launch") = nullptr, py::arg("shared_routed_post_scale") = py::none(), py::kw_only(),
          py::arg("num_ai_cores") = py::none());
}

}  // namespace deep_gemm::mega_moe
