#include <memory>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <algorithm>
#include <limits>
#include <vector>
#include <pybind11/functional.h>

#include "hccl/hccl.h"
#include "exception.hpp"
#include "deep_ep.hpp"
#include "profiling/adapters/fused_deep_moe_a5/fused_deep_moe_a5_profile_adapter.hpp"
#include "pytorch_npu_helper.hpp"
#include "torch_npu/csrc/aten/common/from_blob.h"
#include "cam_moe_layered_comm_context.hpp"
#include "cam_moe_layered_plan.h"

namespace deep_ep {
constexpr int PADDING_SIZE = 1;
constexpr size_t HCOMM_NAME_LEN = 128;
constexpr int64_t NO_SCALES = 0;
constexpr int64_t DYNAMIC_SCALES = 2;
constexpr int64_t MXFP8_SCALES = 3;
constexpr int64_t MXFP4_SCALES = 4;
constexpr int64_t PER_TOKEN_FP8_SCALES = 5;
constexpr int64_t FUSED_DEEP_MOE_ACTIVATION_SWIGLU = 0;
constexpr int64_t FUSED_DEEP_MOE_ACTIVATION_SITU = 1;
#if !defined(DEEPEP_USE_MX_FUSED_MOE)
constexpr int FUSED_DEEP_MOE_NO_QUANT = 0;
constexpr int FUSED_DEEP_MOE_INT8_QUANT = 1;
#endif
constexpr uint32_t MX_BLOCK_SIZE = 32;
constexpr uint32_t MXFP4_HALF = 2;
constexpr int LOCAL_RANK_SIZE = 8;
constexpr int MAX_BATCH_SIZE = 4096;
constexpr int EXPERT_DATA_SIZE = 1 + MAX_BATCH_SIZE;  // 4097
constexpr int A3_MAX_HCCS_PEERS = 384;
constexpr int A2_MAX_HCCS_PEERS = 8;
constexpr uint32_t MAX_ROUNDS = 256;
constexpr uint32_t MIN_TOKENS_PER_ROUND = 32;
constexpr uint32_t MAX_TOKENS_PER_ROUND = 8192;
constexpr uint32_t MAX_TOTAL_TOKENS = 131072;
#ifdef __DAV_C310__
extern "C" HcclResult HcomGetCommHandleByGroup(const char *groupName, HcclComm *comm) __attribute__((weak));
#endif

#if DEEPEP_CANN_VERSION_NUM >= DEEPEP_LAYERED_MIN_CANN_VERSION
CamMoeLayeredProtocol GetLayeredProtocol(op::SocVersion socVersion)
{
    const char *value = std::getenv("DEEPEP_LAYERED_PROTOCAL");

    if (socVersion == op::SocVersion::ASCEND910_93) {
        EP_HOST_ASSERT_S(value == nullptr || std::strcmp(value, "roce") == 0, "DEEPEP_LAYERED_PROTOCAL",
                         " A3 layered communication only supports roce");
        return CAM_MOE_LAYERED_PROTOCOL_ROCE;
    }

    if (socVersion == op::SocVersion::ASCEND950 && value == nullptr) {
        return CAM_MOE_LAYERED_PROTOCOL_ROCE;
    }
    if (value != nullptr && std::strcmp(value, "roce") == 0) {
        return CAM_MOE_LAYERED_PROTOCOL_ROCE;
    }
    if (socVersion == op::SocVersion::ASCEND950 && value != nullptr && std::strcmp(value, "uboe") == 0) {
        return CAM_MOE_LAYERED_PROTOCOL_UBOE;
    }
    EP_HOST_ASSERT_S(false, "DEEPEP_LAYERED_PROTOCAL", " must be roce on A3, or roce/uboe on A5");
    return CAM_MOE_LAYERED_PROTOCOL_ROCE;
}
#endif

Buffer::Buffer(int64_t rank, int64_t num_ranks, int64_t num_nvl_bytes, int64_t num_rdma_bytes, bool low_latency_mode,
               std::string moe_all_to_all_group_name)
    : rank(rank),
      num_ranks(num_ranks),
      num_nvl_bytes(num_nvl_bytes),
      num_rdma_bytes(num_rdma_bytes),
      low_latency_mode(low_latency_mode),
      moe_all_to_all_group_name(moe_all_to_all_group_name)
{
    rdma_rank = rank;
    EP_HOST_ASSERT(0 <= rank and rank < num_ranks);
    ACL_CHECK(aclrtGetDevice(&device_id));

    soc_version = op::GetCurrentPlatformInfo().GetSocVersion();
    num_rdma_ranks = 1;
    num_nvl_ranks = num_ranks;
    rdma_rank = rank;
    nvl_rank = rank;

    if (soc_version == op::SocVersion::ASCEND910B) {
        num_rdma_ranks = std::max(static_cast<int64_t>(1), num_ranks / A2_MAX_HCCS_PEERS);
        num_nvl_ranks = std::min(num_ranks, static_cast<int64_t>(A2_MAX_HCCS_PEERS));
        rdma_rank = rank / A2_MAX_HCCS_PEERS;
        nvl_rank = rank % A2_MAX_HCCS_PEERS;
    }

    const bool isA3OrA5 = soc_version == op::SocVersion::ASCEND910_93 || soc_version == op::SocVersion::ASCEND950;
    if (isA3OrA5 && std::getenv("DEEPEP_LAYERED_RANKS_PER_SERVER") != nullptr) {
#if DEEPEP_CANN_VERSION_NUM >= DEEPEP_LAYERED_MIN_CANN_VERSION
        const LayeredTopology topology = layered_topology(rank, num_ranks);
        num_rdma_ranks = topology.server_num;
        num_nvl_ranks = topology.ranks_per_server;
        rdma_rank = rank / topology.ranks_per_server;
        nvl_rank = rank % topology.ranks_per_server;
        layered_mode = num_rdma_ranks > 1;
        if (layered_mode) {
            layered_protocol = GetLayeredProtocol(soc_version);
        }
#else
        EP_HOST_ASSERT_S(false, "DEEPEP_LAYERED_RANKS_PER_SERVER",
                         " layered communication requires CANN 9.2.0 or newer; upgrade CANN or remove this variable");
#endif
    }

    if (moe_all_to_all_group_name.empty()) {
        // ep domain
        HcclRootInfo rootInfo;
        HcclGetRootInfo(&rootInfo);
        // 初始化通信域
        HcclCommInitRootInfo(num_ranks, &rootInfo, device_id, &ep_comm);
    } else {
        EP_HOST_ASSERT(moe_all_to_all_group_name.size() < HCOMM_NAME_LEN);
    }

#if defined(__DAV_C310__) && DEEPEP_CANN_VERSION_NUM >= DEEPEP_LAYERED_MIN_CANN_VERSION
    if (layered_mode && soc_version == op::SocVersion::ASCEND950) {
        HcclComm layeredComm = ep_comm;
        char contextGroup[HCOMM_NAME_LEN] = {};
        if (!moe_all_to_all_group_name.empty()) {
            EP_HOST_ASSERT_S(HcomGetCommHandleByGroup != nullptr, "normal layered A5",
                             " HCCL group lookup is unavailable");
            HCCL_CHECK(HcomGetCommHandleByGroup(moe_all_to_all_group_name.c_str(), &layeredComm));
            std::memcpy(contextGroup, moe_all_to_all_group_name.data(), moe_all_to_all_group_name.size() + 1U);
        } else {
            HCCL_CHECK(HcclGetCommName(layeredComm, contextGroup));
        }
        layered_context_manager = std::make_unique<LayeredCommContextManager>();
        const char *protocolName = layered_protocol == CAM_MOE_LAYERED_PROTOCOL_ROCE ? "roce" : "uboe";
        const std::string contextTag = std::string("deepep_layered_v3_") + contextGroup + "_" + protocolName;
        LayeredCommResource resource;
        const HcclResult contextRet = layered_context_manager->Create(
            layeredComm, contextTag, layered_protocol, static_cast<uint32_t>(num_nvl_ranks), 1U, resource);
        HCCL_CHECK(contextRet);
        layered_window_bytes = resource.windowBytes;
        const int64_t elements =
            static_cast<int64_t>((sizeof(CamMoeLayeredCommContext) + sizeof(int32_t) - 1U) / sizeof(int32_t));
        auto options = at::TensorOptions().dtype(at::kInt).device(at::Device(at::kPrivateUse1, device_id));
        layered_context = at_npu::native::from_blob(resource.engineContext, {elements}, options);
    }
#endif

    this->shared_expert_rank_num = get_value_from_env("MOE_SHARED_EXPERT_RANK_NUM", 0);
    const char *roundEnv = std::getenv("DEEPEP_NORMAL_LONG_SEQ_ROUND");
    const char *tokensEnv = std::getenv("DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS");
    this->combine_enable_long_seq = get_value_from_env("DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ", 0);
    bool roundSet = (roundEnv != nullptr);
    bool tokensSet = (tokensEnv != nullptr);

    // 检查设置状态
    EP_HOST_ASSERT(roundSet == tokensSet);

    // 未设置时使用默认值
    if (!roundSet && !tokensSet) {
        this->round = 1;
        this->per_round_tokens = 8192;
    } else {
        // 转换并验证数值
        char *end;
        long r = std::strtol(roundEnv, &end, 10);
        EP_HOST_ASSERT(*end == '\0' && r >= 1 && r <= MAX_ROUNDS);
        long t = std::strtol(tokensEnv, &end, 10);
        EP_HOST_ASSERT(*end == '\0' && t >= MIN_TOKENS_PER_ROUND && t <= MAX_TOKENS_PER_ROUND);
        // 验证乘积限制
        EP_HOST_ASSERT_S(r * t <= MAX_TOTAL_TOKENS, "DEEPEP_NORMAL_LONG_SEQ_ROUND (", r,
                         ") * DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS (", t, ") must not exceed MAX_TOTAL_TOKENS (",
                         MAX_TOTAL_TOKENS, ").");
        round = static_cast<int>(r);
        per_round_tokens = static_cast<int>(t);
    }
}

Buffer::~Buffer() noexcept(false)
{
    if (ep_comm != nullptr) {
        HcclCommDestroy(ep_comm);
        ep_comm = nullptr;
    }
}

bool Buffer::is_available() const
{
    return available;
}

std::tuple<torch::Tensor, std::optional<torch::Tensor>, torch::Tensor, torch::Tensor, std::optional<EventHandle>>
Buffer::get_dispatch_layout(const torch::Tensor &topk_idx, int num_experts, std::optional<EventHandle> &previous_event,
                            bool async, bool allocate_on_comm_stream)
{
    EP_HOST_ASSERT(topk_idx.dim() == 2);
    EP_HOST_ASSERT(topk_idx.is_contiguous());
    EP_HOST_ASSERT(num_experts > 0);
    const int num_tokens = topk_idx.size(0);
    const int num_topk = topk_idx.size(1);
    EP_HOST_ASSERT_S(num_tokens >= 0 && num_tokens <= static_cast<int>(MAX_TOTAL_TOKENS), "num_tokens (", num_tokens,
                     ") must be in the range [0, ", MAX_TOTAL_TOKENS, "].");
    EP_HOST_ASSERT_S(per_round_tokens >= static_cast<int>(MIN_TOKENS_PER_ROUND) &&
                         per_round_tokens <= static_cast<int>(MAX_TOKENS_PER_ROUND),
                     "per_round_tokens (", per_round_tokens, ") must be in the range [", MIN_TOKENS_PER_ROUND, ", ",
                     MAX_TOKENS_PER_ROUND, "].");
    EP_HOST_ASSERT_S(rank >= 0 && rank < num_ranks, "rank (", rank, ") must be in the range [0, ", num_ranks, ").");
    const int configured_capacity = round * per_round_tokens;
    EP_HOST_ASSERT_S(num_tokens <= configured_capacity, "num_tokens (", num_tokens,
                     ") must not exceed the configured capacity (", configured_capacity, "), calculated as round (",
                     round, ") * per_round_tokens (", per_round_tokens, ").");

    const int64_t actual_rounds = (static_cast<int64_t>(num_tokens) + per_round_tokens - 1) / per_round_tokens;
    EP_HOST_ASSERT_S(actual_rounds <= static_cast<int>(MAX_ROUNDS), "actual_rounds (", actual_rounds,
                     ") must not exceed MAX_ROUNDS (", MAX_ROUNDS, ").");
    const int local_ranksize = layered_mode ? static_cast<int>(num_nvl_ranks) : LOCAL_RANK_SIZE;
    auto server_num = num_ranks / local_ranksize;
    auto device = topk_idx.device();

    auto num_tokens_per_expert = at::zeros({round, num_experts}, at::dtype(at::kInt).device(device));
    auto num_tokens_per_rank = at::zeros({num_ranks}, at::dtype(at::kInt).device(device));
    auto is_token_in_rank = at::zeros({num_tokens, num_ranks}, at::dtype(at::kInt).device(device));
    const int notify_send_data_size =
        num_experts * EXPERT_DATA_SIZE + server_num + MAX_BATCH_SIZE * (1 + 2 * server_num + 2 * num_topk);
    /*
    The notify send data is constructed by 7 parameters and the 7 parameters are ordered as follows:
    1. the number of the tokens that every expert received from this NPU.
       size:[numExpert]
    2. The number of tokens received by each server from this NPU (deduplicated).
       size:[serverNum]
    3. The number of tokens sent from this NPU to each server (without deduplication).
       size:[MAX_BS, serverNum]
    4. The number of servers each token is sent to by this NPU.
       size:[MAX_BS]
    5. The order in which each token of this NPU is sent to various servers.
       size:[MAX_BS, serverNum]
    6. The order in which each token is sent to the expert.
       size:[MAX_BS, numTopk]
    7. The expert that each token is sent to.
       size:[MAX_BS, numTopk]
    8. The server offset of tokens received by each expert from this NPU.
       size:[numExpert, MAX_BS]
    */
    auto send_token_idx_small = at::zeros({num_tokens, num_topk}, at::dtype(at::kInt).device(device));
    auto notify_send_data = at::zeros({notify_send_data_size}, at::dtype(at::kInt).device(device));
    int32_t rank_id = static_cast<int>(rank);
    EXEC_NPU_CMD(aclnnDispatchLayout, topk_idx, num_tokens, num_ranks, num_experts, num_topk, local_ranksize,
                 per_round_tokens, rank_id, num_tokens_per_rank, num_tokens_per_expert, is_token_in_rank,
                 notify_send_data, send_token_idx_small);

    this->notify_send_data = notify_send_data;
    this->send_token_idx_small = send_token_idx_small;
    this->notify_send_data_size = notify_send_data_size;

    std::optional<torch::Tensor> num_tokens_per_rdma_rank = std::nullopt;
    std::optional<EventHandle> output_event = std::nullopt;

    auto num_tokens_per_expert_one_dim = num_tokens_per_expert.flatten();
    return std::make_tuple(num_tokens_per_rank, num_tokens_per_rdma_rank, num_tokens_per_expert_one_dim,
                           is_token_in_rank, output_event);
}

torch::Tensor Buffer::get_notify_send_data()
{
    return this->notify_send_data;
}

int Buffer::get_num_rdma_ranks() const
{
    return static_cast<int>(num_rdma_ranks);
}

int Buffer::get_rdma_rank() const
{
    return static_cast<int>(rdma_rank);
}

std::tuple<at::Tensor, std::optional<at::Tensor>, std::optional<at::Tensor>, std::optional<at::Tensor>,
           std::vector<int>, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, std::optional<EventHandle>>
Buffer::intranode_dispatch(const at::Tensor &x, const std::optional<at::Tensor> &x_scales,
                           const std::optional<at::Tensor> &topk_idx, const std::optional<at::Tensor> &topk_weights,
                           const std::optional<at::Tensor> &num_tokens_per_rank, const at::Tensor &is_token_in_rank,
                           const std::optional<at::Tensor> &num_tokens_per_expert, int cached_num_recv_tokens,
                           const std::optional<at::Tensor> &cached_rank_prefix_matrix,
                           const std::optional<at::Tensor> &cached_channel_prefix_matrix,
                           const std::optional<at::Tensor> &dispatch_wait_recv_cost_stats, int expert_alignment,
                           int num_worst_tokens, const Config &config, std::optional<EventHandle> &previous_event,
                           bool async, bool allocate_on_comm_stream, bool use_quant, const std::string &quant_type)
{
    // One channel use two blocks, even-numbered blocks for sending, odd-numbered blocks for receiving.
    EP_HOST_ASSERT(config.num_sms % 2 == 0);
    int num_channels = config.num_sms / 2;

    int64_t tp_size = 1;
    int64_t tp_rank = 0;
    bool is_mxfp8_quant = false;
    auto recv_topk_idx = std::optional<at::Tensor>();
    auto recv_topk_weights = std::optional<at::Tensor>();
    // Wait streams
    std::optional<EventHandle> event;
    auto rank_prefix_matrix = at::empty({num_ranks, num_ranks}, at::dtype(at::kInt).device(x.device()));
    auto channel_prefix_matrix = at::empty({num_ranks, num_channels}, at::dtype(at::kInt).device(x.device()));
    auto recv_channel_prefix_matrix = at::empty({num_ranks, num_channels}, at::dtype(at::kInt).device(x.device()));
    at::Tensor new_x = x;
    EP_HOST_ASSERT(num_tokens_per_rank.has_value());
    EP_HOST_ASSERT(num_tokens_per_expert.has_value());

    // Type checks
    EP_HOST_ASSERT(num_tokens_per_expert->scalar_type() == at::kInt);
    EP_HOST_ASSERT(num_tokens_per_rank->scalar_type() == at::kInt);

    // Shape and contiguous checks
    EP_HOST_ASSERT(new_x.dim() == 2 and new_x.is_contiguous());
    EP_HOST_ASSERT(num_tokens_per_expert->dim() == 1 and num_tokens_per_expert->is_contiguous());
    EP_HOST_ASSERT(num_tokens_per_expert->size(0) % num_ranks == 0);
    EP_HOST_ASSERT(num_tokens_per_rank->dim() == 1 and num_tokens_per_rank->is_contiguous());
    EP_HOST_ASSERT(num_tokens_per_rank->size(0) == num_ranks);

    auto num_tokens = static_cast<int>(new_x.size(0)), hidden = static_cast<int>(new_x.size(1));
    auto num_experts = static_cast<int64_t>(num_tokens_per_expert->size(0) / round);
    auto num_local_experts = static_cast<int>(num_experts / num_ranks);

    // Top-k checks
    int num_topk = 0;
    EP_HOST_ASSERT(topk_idx.has_value());
    at::Tensor expert_ids = topk_idx.value().to(at::kInt);
    if (topk_idx.has_value()) {
        num_topk = static_cast<int>(topk_idx->size(1));
        EP_HOST_ASSERT(num_experts > 0);
        EP_HOST_ASSERT(topk_idx->dim() == 2 and topk_idx->is_contiguous());
        EP_HOST_ASSERT(topk_weights->dim() == 2 and topk_weights->is_contiguous());
        EP_HOST_ASSERT(num_tokens == topk_idx->size(0));
        EP_HOST_ASSERT(num_topk == topk_weights->size(1));
        EP_HOST_ASSERT(topk_weights->scalar_type() == at::kFloat);
    }

    // FP8 scales checks
    float *x_scales_ptr = nullptr;
    int num_scales = 0, scale_token_stride = 0, scale_hidden_stride = 0;
    if (x_scales.has_value()) {
        EP_HOST_ASSERT(new_x.element_size() == 1);
        EP_HOST_ASSERT(x_scales->scalar_type() == at::kFloat or x_scales->scalar_type() == at::kInt);
        EP_HOST_ASSERT(x_scales->dim() == 2);
        EP_HOST_ASSERT(x_scales->size(0) == num_tokens);
        num_scales = x_scales->dim() == 1 ? 1 : static_cast<int>(x_scales->size(1));
        x_scales_ptr = static_cast<float *>(x_scales->data_ptr());
        scale_token_stride = static_cast<int>(x_scales->stride(0));
        scale_hidden_stride = static_cast<int>(x_scales->stride(1));
    }

    at::Tensor dispatch_wait_recv_cost_stats_out;
    if (dispatch_wait_recv_cost_stats.has_value()) {
        EP_HOST_ASSERT(dispatch_wait_recv_cost_stats->scalar_type() == torch::kInt32);
        EP_HOST_ASSERT(dispatch_wait_recv_cost_stats->dim() == 1 and dispatch_wait_recv_cost_stats->is_contiguous());
        EP_HOST_ASSERT(dispatch_wait_recv_cost_stats->size(0) == num_ranks);
        dispatch_wait_recv_cost_stats_out = dispatch_wait_recv_cost_stats.value();
    }

    int send_per_group = 3;  // (send_to_expert_num, send_to_expert_offset, send_rank_tokens)

    auto send_data = torch::empty({round, num_experts * send_per_group}, at::dtype(at::kInt).device(x.device()));
    int64_t send_count = send_per_group * num_local_experts * num_ranks * round;

    auto send_data_offset = torch::empty({round, num_experts}, at::dtype(at::kInt).device(x.device()));
    at::Tensor recv_data = torch::empty({round, num_experts * send_per_group}, at::dtype(at::kInt).device(x.device()));
    // get ep name
    char hcom_ep_name[HCOMM_NAME_LEN];
    if (!moe_all_to_all_group_name.empty()) {
        std::memcpy(hcom_ep_name, moe_all_to_all_group_name.data(), moe_all_to_all_group_name.size() + 1);
    } else {
        HCCL_CHECK(HcclGetCommName(ep_comm, hcom_ep_name));
    }
    // Merge max_bs / total_recv_token / recv_tokens_per_expert into one contiguous buffer,
    // layout [max_bs, total_recv_token, recv_tokens_per_expert(round*num_local_experts)],
    // so a single D2H read after notify_dispatch fetches all values back, eliminating multiple host sync stalls.
    const int64_t nel = static_cast<int64_t>(num_local_experts);
    at::Tensor recv_header =
        torch::empty({2 + static_cast<int64_t>(round) * nel}, at::dtype(at::kInt).device(x.device()));
    at::Tensor max_bs = recv_header.narrow(0, 0, 1);
    at::Tensor total_recv_token = recv_header.narrow(0, 1, 1);
    at::Tensor recv_tokens_per_expert = recv_header.narrow(0, 2, static_cast<int64_t>(round) * nel);
    at::Tensor recv_offset = at::empty({round, num_experts}, at::dtype(at::kInt).device(x.device()));
    at::Tensor recv_count = at::empty({round, num_experts}, at::dtype(at::kInt).device(x.device()));
    at::Tensor expert_global_offset = at::empty({num_local_experts}, at::dtype(at::kInt).device(x.device()));
    at::Tensor srcrank_in_expert_offset =
        at::empty({num_local_experts * num_ranks}, at::dtype(at::kInt).device(x.device()));
    at::Tensor r_in_srcrank_offset =
        at::empty({num_local_experts * num_ranks * round}, at::dtype(at::kInt).device(x.device()));

    int64_t local_rank_size = num_ranks;
    int64_t local_rank_id = rank % local_rank_size;
    auto new_num_tokens_per_expert = num_tokens_per_expert.value();
    std::vector<int> num_recv_tokens_per_expert_list;
    // indicates the value type of the output num_recv_tokens_per_expert_list, with a range of [0, 1]
    // 0 means the prefix sum of the number of tokens received by each expert;
    // 1 means the number of tokens received by each expert (default)
    int expert_token_nums_type = get_value_from_env("MOE_EXPERT_TOKEN_NUMS_TYPE", 1);
    EP_HOST_ASSERT(expert_token_nums_type == 1 or expert_token_nums_type == 0);

    EXEC_NPU_CMD(aclnnNotifyDispatch, send_data, new_num_tokens_per_expert, send_count, num_tokens,
                 hcom_ep_name,  // commGroup
                 num_ranks,     // rankSize
                 rank,          // rankId
                 local_rank_size, local_rank_id, round, per_round_tokens, send_data_offset, recv_data, recv_count,
                 recv_offset, expert_global_offset, srcrank_in_expert_offset, r_in_srcrank_offset, total_recv_token,
                 max_bs, recv_tokens_per_expert);
    auto send_token_idx_small = this->send_token_idx_small;
    // Read back the whole recv_header with a single D2H; max_bs / total_recv_token / recv_tokens_per_expert
    // are all taken from the host cache, avoiding host sync stalls from multiple independent reads around dispatch.
    auto recv_header_cpu = recv_header.to(at::kCPU);
    const int32_t *header_ptr = recv_header_cpu.data_ptr<int32_t>();
    real_max_bs = static_cast<int64_t>(std::max(static_cast<int>(header_ptr[0]), static_cast<int>(num_worst_tokens)));

    // dispatch算子内部按照 min(per_round_tokens, real_max_bs)来预留显存
    int64_t global_bs = static_cast<int64_t>(std::min(static_cast<int64_t>(per_round_tokens), real_max_bs) * num_ranks);

    int64_t trt = static_cast<int64_t>(header_ptr[1]);
    int num_recv_tokens = (trt == 0) ? 1 : trt;
    is_mxfp8_quant = use_quant && (quant_type == "mx_fp8_e4m3" || quant_type == "mx_fp8_e5m2");
    bool is_mxfp4_quant = use_quant && (quant_type == "mx_fp4_e2m1");
    bool is_pertoken_fp8_quant = use_quant && quant_type == "pertoken_fp8_e4m3";
    int64_t quant_mode =
        use_quant
            ? (is_mxfp8_quant
                   ? MXFP8_SCALES
                   : (is_mxfp4_quant ? MXFP4_SCALES : (is_pertoken_fp8_quant ? PER_TOKEN_FP8_SCALES : DYNAMIC_SCALES)))
            : NO_SCALES;
#ifndef __DAV_C310__
    const bool is_a5_only_quant = is_mxfp8_quant || is_mxfp4_quant || is_pertoken_fp8_quant;
    if (is_a5_only_quant) {
        EP_HOST_ASSERT_S(false, quant_type, " is not supported on this device, please use int8 or bf16 instead.");
    }
#endif
    at::Tensor expandx_out;
    at::Tensor dynamic_scales_out;
#ifdef __DAV_C310__
    if (quant_mode == MXFP8_SCALES) {
        if (quant_type == "mx_fp8_e5m2") {
            expandx_out = torch::empty({num_recv_tokens, hidden}, at::dtype(at::kFloat8_e5m2).device(x.device()));
        } else {
            expandx_out = torch::empty({num_recv_tokens, hidden}, at::dtype(at::kFloat8_e4m3fn).device(x.device()));
        }
        dynamic_scales_out =
            torch::empty({num_recv_tokens * hidden / MX_BLOCK_SIZE}, at::dtype(at::kFloat8_e8m0fnu).device(x.device()));
    } else if (quant_mode == PER_TOKEN_FP8_SCALES) {
        expandx_out = torch::empty({num_recv_tokens, hidden}, at::dtype(at::kFloat8_e4m3fn).device(x.device()));
        dynamic_scales_out = torch::empty({num_recv_tokens}, at::dtype(at::kFloat).device(x.device()));
    } else if (quant_mode == MXFP4_SCALES) {
        expandx_out =
            torch::empty({num_recv_tokens, hidden / MXFP4_HALF}, at::dtype(at::kFloat4_e2m1fn_x2).device(x.device()));
        dynamic_scales_out =
            torch::empty({num_recv_tokens * hidden / MX_BLOCK_SIZE}, at::dtype(at::kFloat8_e8m0fnu).device(x.device()));
    } else
#endif
    {
        expandx_out = use_quant ? torch::empty({num_recv_tokens, hidden}, at::dtype(at::kChar).device(x.device()))
                                : torch::empty({num_recv_tokens, hidden}, x.options());
        dynamic_scales_out = torch::empty({num_recv_tokens}, at::dtype(at::kFloat).device(x.device()));
    }
    auto expand_idx_out = torch::empty({num_recv_tokens * 3}, at::dtype(at::kInt).device(x.device()));
    if (topk_idx.has_value()) {
        recv_topk_idx = at::empty({trt, num_topk}, topk_idx->options());
        recv_topk_weights = at::empty({trt, num_topk}, topk_weights->options());
    }
    EXEC_NPU_CMD(aclnnCamMoeDispatchNormal, new_x, expert_ids, send_data_offset, send_token_idx_small, recv_offset,
                 recv_count, expert_global_offset, srcrank_in_expert_offset, r_in_srcrank_offset, hcom_ep_name,
                 num_ranks,  // rankSize
                 rank,       // rankId
                 hcom_ep_name, tp_size, tp_rank, num_experts, quant_mode, real_max_bs, global_bs, round,
                 per_round_tokens, expandx_out, dynamic_scales_out, expand_idx_out, dispatch_wait_recv_cost_stats_out);
    const int32_t *recv_token_per_exp_ptr = header_ptr + 2;

    int token_cnt = 0;
    // 多轮处理为一维
    std::vector<int> round_recv_tokens_per_expert;
    round_recv_tokens_per_expert.resize(num_local_experts);
    for (int r = 0; r < round; r++) {
        for (int local_e = 0; local_e < num_local_experts; ++local_e) {
            int current_tokens = static_cast<int>(recv_token_per_exp_ptr[r * num_local_experts + local_e]);
            token_cnt = round_recv_tokens_per_expert[local_e] + current_tokens;
            round_recv_tokens_per_expert[local_e] = token_cnt;
        }
    }

    token_cnt = 0;
    for (int local_e = 0; local_e < num_local_experts; ++local_e) {
        int current_tokens = static_cast<int>(round_recv_tokens_per_expert[local_e]);
        token_cnt = (expert_token_nums_type == 0) ? token_cnt + current_tokens : current_tokens;
        num_recv_tokens_per_expert_list.emplace_back(token_cnt);
    }

    auto recv_count_one_dim = recv_count.sum(0, false).to(at::kInt);
    // Return values
    return {expandx_out,
            dynamic_scales_out,
            recv_topk_idx,
            recv_topk_weights,
            num_recv_tokens_per_expert_list,
            rank_prefix_matrix,
            channel_prefix_matrix,
            recv_channel_prefix_matrix,
            expand_idx_out,
            recv_count_one_dim,
            event};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
Buffer::notify_verify(const at::Tensor &x, const std::optional<at::Tensor> &x_scales,
                      const std::optional<at::Tensor> &topk_idx, const std::optional<at::Tensor> &topk_weights,
                      const std::optional<at::Tensor> &num_tokens_per_rank, const at::Tensor &is_token_in_rank,
                      const std::optional<at::Tensor> &num_tokens_per_expert, int cached_num_recv_tokens,
                      const std::optional<at::Tensor> &cached_rank_prefix_matrix,
                      const std::optional<at::Tensor> &cached_channel_prefix_matrix,
                      const std::optional<at::Tensor> &dispatch_wait_recv_cost_stats, int expert_alignment,
                      int num_worst_tokens, const Config &config, std::optional<EventHandle> &previous_event,
                      bool async, bool allocate_on_comm_stream, bool use_quant)
{
    EP_HOST_ASSERT_S(!layered_mode, "notify_verify",
                     " is not supported for normal layered mode; dispatch builds the plan");
    // One channel use two blocks, even-numbered blocks for sending, odd-numbered blocks for receiving.
    EP_HOST_ASSERT(config.num_sms % 2 == 0);
    int num_channels = config.num_sms / 2;

    int64_t tp_size = 1;
    int64_t tp_rank = 0;
    int64_t quant_mode = use_quant ? DYNAMIC_SCALES : NO_SCALES;
    auto recv_topk_idx = std::optional<at::Tensor>();
    auto recv_topk_weights = std::optional<at::Tensor>();
    // Wait streams
    std::optional<EventHandle> event;
    auto rank_prefix_matrix = at::empty({num_ranks, num_ranks}, at::dtype(at::kInt).device(x.device()));
    auto channel_prefix_matrix = at::empty({num_ranks, num_channels}, at::dtype(at::kInt).device(x.device()));
    auto recv_channel_prefix_matrix = at::empty({num_ranks, num_channels}, at::dtype(at::kInt).device(x.device()));
    at::Tensor new_x = x;

    EP_HOST_ASSERT(num_tokens_per_rank.has_value());
    EP_HOST_ASSERT(num_tokens_per_expert.has_value());

    // Type checks
    EP_HOST_ASSERT(num_tokens_per_expert->scalar_type() == at::kInt);
    EP_HOST_ASSERT(num_tokens_per_rank->scalar_type() == at::kInt);

    // Shape and contiguous checks
    EP_HOST_ASSERT(new_x.dim() == 2 and new_x.is_contiguous());
    EP_HOST_ASSERT(num_tokens_per_expert->dim() == 1 and num_tokens_per_expert->is_contiguous());
    EP_HOST_ASSERT(num_tokens_per_expert->size(0) % num_ranks == 0);
    EP_HOST_ASSERT(num_tokens_per_rank->dim() == 1 and num_tokens_per_rank->is_contiguous());
    EP_HOST_ASSERT(num_tokens_per_rank->size(0) == num_ranks);

    auto num_tokens = static_cast<int>(new_x.size(0)), hidden = static_cast<int>(new_x.size(1));
    auto num_experts = static_cast<int64_t>(num_tokens_per_expert->size(0) / round);
    auto num_local_experts = static_cast<int>(num_experts / num_ranks);

    // Top-k checks
    int num_topk = 0;
    EP_HOST_ASSERT(topk_idx.has_value());
    at::Tensor expert_ids = topk_idx.value().to(at::kInt);
    if (topk_idx.has_value()) {
        num_topk = static_cast<int>(topk_idx->size(1));
        EP_HOST_ASSERT(num_experts > 0);
        EP_HOST_ASSERT(topk_idx->dim() == 2 and topk_idx->is_contiguous());
        EP_HOST_ASSERT(topk_weights->dim() == 2 and topk_weights->is_contiguous());
        EP_HOST_ASSERT(num_tokens == expert_ids.size(0));
        EP_HOST_ASSERT(num_topk == topk_weights->size(1));
        EP_HOST_ASSERT(topk_weights->scalar_type() == at::kFloat);
    }

    // FP8 scales checks
    float *x_scales_ptr = nullptr;
    int num_scales = 0, scale_token_stride = 0, scale_hidden_stride = 0;
    if (x_scales.has_value()) {
        EP_HOST_ASSERT(new_x.element_size() == 1);
        EP_HOST_ASSERT(x_scales->scalar_type() == at::kFloat or x_scales->scalar_type() == at::kInt);
        EP_HOST_ASSERT(x_scales->dim() == 2);
        EP_HOST_ASSERT(x_scales->size(0) == num_tokens);
        num_scales = x_scales->dim() == 1 ? 1 : static_cast<int>(x_scales->size(1));
        x_scales_ptr = static_cast<float *>(x_scales->data_ptr());
        scale_token_stride = static_cast<int>(x_scales->stride(0));
        scale_hidden_stride = static_cast<int>(x_scales->stride(1));
    }

    at::Tensor dispatch_wait_recv_cost_stats_out;
    if (dispatch_wait_recv_cost_stats.has_value()) {
        EP_HOST_ASSERT(dispatch_wait_recv_cost_stats->scalar_type() == torch::kInt32);
        EP_HOST_ASSERT(dispatch_wait_recv_cost_stats->dim() == 1 and dispatch_wait_recv_cost_stats->is_contiguous());
        EP_HOST_ASSERT(dispatch_wait_recv_cost_stats->size(0) == num_ranks);
        dispatch_wait_recv_cost_stats_out = dispatch_wait_recv_cost_stats.value();
    }

    int send_per_group = 3;  // (send_to_expert_num, send_to_expert_offset, send_rank_tokens)

    auto send_data = torch::empty({round, num_experts * send_per_group}, at::dtype(at::kInt).device(x.device()));
    int64_t send_count = send_per_group * num_local_experts * num_ranks * round;

    auto send_data_offset = torch::empty({round, num_experts}, at::dtype(at::kInt).device(x.device()));
    at::Tensor recv_data = torch::empty({round, num_experts * send_per_group}, at::dtype(at::kInt).device(x.device()));
    // get ep name
    char hcom_ep_name[HCOMM_NAME_LEN];
    if (!moe_all_to_all_group_name.empty()) {
        std::memcpy(hcom_ep_name, moe_all_to_all_group_name.data(), moe_all_to_all_group_name.size() + 1);
    } else {
        HCCL_CHECK(HcclGetCommName(ep_comm, hcom_ep_name));
    }
    at::Tensor total_recv_token = torch::empty({1}, at::dtype(at::kInt).device(x.device()));
    at::Tensor recv_offset = at::empty({round, num_experts}, at::dtype(at::kInt).device(x.device()));
    at::Tensor recv_count = at::empty({round, num_experts}, at::dtype(at::kInt).device(x.device()));
    at::Tensor max_bs = torch::empty({1}, at::dtype(at::kInt).device(x.device()));
    at::Tensor recv_tokens_per_expert =
        torch::empty({round * num_local_experts}, at::dtype(at::kInt).device(x.device()));
    at::Tensor expert_global_offset = at::empty({num_local_experts}, at::dtype(at::kInt).device(x.device()));
    at::Tensor srcrank_in_expert_offset =
        at::empty({num_local_experts * num_ranks}, at::dtype(at::kInt).device(x.device()));
    at::Tensor r_in_srcrank_offset =
        at::empty({num_local_experts * num_ranks * round}, at::dtype(at::kInt).device(x.device()));

    int64_t local_rank_size = num_ranks;
    int64_t local_rank_id = rank % local_rank_size;
    auto new_num_tokens_per_expert = num_tokens_per_expert.value();
    std::vector<int> num_recv_tokens_per_expert_list;
    // indicates the value type of the output num_recv_tokens_per_expert_list, with a range of [0, 1]
    // 0 means the prefix sum of the number of tokens received by each expert;
    // 1 means the number of tokens received by each expert (default)
    int expert_token_nums_type = get_value_from_env("MOE_EXPERT_TOKEN_NUMS_TYPE", 1);
    EP_HOST_ASSERT(expert_token_nums_type == 1 or expert_token_nums_type == 0);

    EXEC_NPU_CMD(aclnnNotifyDispatch, send_data, new_num_tokens_per_expert, send_count, num_tokens,
                 hcom_ep_name,  // commGroup
                 num_ranks,     // rankSize
                 rank,          // rankId
                 local_rank_size, local_rank_id, round, per_round_tokens, send_data_offset, recv_data, recv_count,
                 recv_offset, expert_global_offset, srcrank_in_expert_offset, r_in_srcrank_offset, total_recv_token,
                 max_bs, recv_tokens_per_expert);

    return {recv_data,           recv_count,       recv_offset, expert_global_offset,  srcrank_in_expert_offset,
            r_in_srcrank_offset, total_recv_token, max_bs,      recv_tokens_per_expert};
}

void Buffer::clean_low_latency_buffer(int num_max_dispatch_tokens_per_rank, int hidden, int num_experts)
{
    return;
}

std::tuple<torch::Tensor, std::optional<torch::Tensor>, std::optional<EventHandle>>
Buffer::intranode_combine(const torch::Tensor &x, const torch::Tensor &topk_idx,
                          const std::optional<torch::Tensor> &topk_weights, const torch::Tensor &src_idx,
                          const torch::Tensor &send_head, const std::optional<at::Tensor> &combine_send_cost_stats)
{
    EP_HOST_ASSERT(x.dim() == 2 and x.is_contiguous());
    at::Tensor recv_x = x;
    auto topk_idx_int32 = topk_idx.to(at::kInt);
    at::Tensor token_src_info = src_idx;
    at::Tensor ep_send_counts = send_head;
    auto device = x.device();

    const int num_tokens = topk_idx.size(0);
    const int num_topk = topk_idx.size(1);
    at::Tensor expert_scales;
    // for padding
    if (topk_weights.has_value()) {
        expert_scales = topk_weights.value();
    } else {
        expert_scales = at::ones({num_tokens, num_topk}, at::dtype(at::kFloat).device(device));
    }

    at::Tensor combine_send_cost_stats_out;
    if (combine_send_cost_stats.has_value()) {
        EP_HOST_ASSERT(combine_send_cost_stats->scalar_type() == torch::kInt32);
        EP_HOST_ASSERT(combine_send_cost_stats->dim() == 1 and combine_send_cost_stats->is_contiguous());
        EP_HOST_ASSERT(combine_send_cost_stats->size(0) == num_ranks);
        combine_send_cost_stats_out = combine_send_cost_stats.value();
    }

    int64_t hidden = static_cast<int>(recv_x.size(1));
    at::Tensor tp_send_counts = at::empty({1}, at::dtype(at::kInt).device(device));
    int64_t tp_world_size = 1;
    int64_t tp_rankId = 0;
    int64_t moe_expert_number = send_head.size(0);

    // get ep & tp name
    char hcom_ep_name[HCOMM_NAME_LEN];
    if (!moe_all_to_all_group_name.empty()) {
        std::memcpy(hcom_ep_name, moe_all_to_all_group_name.data(), moe_all_to_all_group_name.size() + 1);
    } else {
        HCCL_CHECK(HcclGetCommName(ep_comm, hcom_ep_name));
    }

    // Combine data
    auto combined_x = torch::empty({expert_scales.size(0), hidden}, x.options());
    std::optional<torch::Tensor> recv_topk_weights;
    std::optional<EventHandle> event;

    int32_t round = this->combine_enable_long_seq ? this->round : 1;
    int32_t per_round_tokens = this->combine_enable_long_seq ? this->per_round_tokens : MAX_TOKENS_PER_ROUND;
    EXEC_NPU_CMD(aclnnCamMoeCombineNormal, recv_x, token_src_info, ep_send_counts, expert_scales, topk_idx_int32,
                 tp_send_counts, hcom_ep_name, num_ranks, rank, hcom_ep_name, tp_world_size, tp_rankId,
                 moe_expert_number, real_max_bs, round, per_round_tokens, combined_x, combine_send_cost_stats_out);

    return {combined_x, recv_topk_weights, event};
}

std::tuple<torch::Tensor, std::optional<torch::Tensor>, std::optional<torch::Tensor>, std::optional<torch::Tensor>,
           std::vector<int>, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
           std::optional<EventHandle>>
Buffer::internode_dispatch(const torch::Tensor &x, const std::optional<torch::Tensor> &x_scales,
                           const std::optional<torch::Tensor> &topk_idx,
                           const std::optional<torch::Tensor> &topk_weights,
                           const std::optional<torch::Tensor> &num_tokens_per_rank,
                           const std::optional<torch::Tensor> &num_tokens_per_rdma_rank,
                           const torch::Tensor &is_token_in_rank,
                           const std::optional<torch::Tensor> &num_tokens_per_expert, const Config &config,
                           std::optional<EventHandle> &previous_event, bool async, bool allocate_on_comm_stream,
                           bool use_quant, int expert_alignment)
{
    // One channel use two blocks, even-numbered blocks for sending, odd-numbered blocks for receiving.
    EP_HOST_ASSERT(config.num_sms % 2 == 0);
    int num_channels = config.num_sms / 2;

    at::Tensor new_x = x;
    EP_HOST_ASSERT(num_tokens_per_rank.has_value());
    EP_HOST_ASSERT(num_tokens_per_expert.has_value());

    // Type checks
    EP_HOST_ASSERT(num_tokens_per_expert->scalar_type() == at::kInt);
    EP_HOST_ASSERT(num_tokens_per_rank->scalar_type() == at::kInt);

    // Shape and contiguous checks
    EP_HOST_ASSERT(new_x.dim() == 2 and new_x.is_contiguous());
    EP_HOST_ASSERT(num_tokens_per_expert->dim() == 1 and num_tokens_per_expert->is_contiguous());
    EP_HOST_ASSERT(num_tokens_per_expert->size(0) % num_ranks == 0);
    EP_HOST_ASSERT(num_tokens_per_rank->dim() == 1 and num_tokens_per_rank->is_contiguous());
    EP_HOST_ASSERT(num_tokens_per_rank->size(0) == num_ranks);

    auto num_tokens = static_cast<int>(new_x.size(0)), hidden = static_cast<int>(new_x.size(1));
    auto num_experts = static_cast<int64_t>(num_tokens_per_expert->size(0));
    auto num_local_experts = static_cast<int>(num_experts / num_ranks);

    // Top-k checks
    int num_topk = 0;
    EP_HOST_ASSERT(topk_idx.has_value());
    at::Tensor expert_ids = topk_idx.value().to(at::kInt);
    if (topk_idx.has_value()) {
        num_topk = static_cast<int>(topk_idx->size(1));
        EP_HOST_ASSERT(num_experts > 0);
        EP_HOST_ASSERT(topk_idx->dim() == 2 and topk_idx->is_contiguous());
        EP_HOST_ASSERT(num_tokens == expert_ids.size(0));
        if (topk_weights.has_value()) {
            EP_HOST_ASSERT(topk_weights->dim() == 2 and topk_weights->is_contiguous());
            EP_HOST_ASSERT(num_tokens == topk_weights->size(0));
            EP_HOST_ASSERT(num_topk == topk_weights->size(1));
            EP_HOST_ASSERT(topk_weights->scalar_type() == at::kFloat);
        }
    }

    auto device = x.device();
    at::Tensor new_topk_weights;
    if (topk_weights.has_value()) {
        new_topk_weights = topk_weights.value();
    } else {
        new_topk_weights = at::ones({num_tokens, num_topk}, at::dtype(at::kFloat).device(device));
    }

#if DEEPEP_CANN_VERSION_NUM >= DEEPEP_LAYERED_MIN_CANN_VERSION
    if (layered_mode) {
        EP_HOST_ASSERT_S(!use_quant, "normal layered dispatch", " currently supports BF16/FP16 only");
        EP_HOST_ASSERT_S(new_x.scalar_type() == at::kBFloat16 || new_x.scalar_type() == at::kHalf,
                         "normal layered dispatch", " currently supports BF16/FP16 only");
        EP_HOST_ASSERT_S(expert_alignment > 0, "normal layered dispatch", " expert_alignment must be positive");
        const int64_t max_bs = static_cast<int64_t>(round) * per_round_tokens;
        EP_HOST_ASSERT_S(max_bs > 0, "normal layered capacity", " must be positive");
        const int32_t slots_per_server = static_cast<int32_t>(max_bs);
        char hcom_ep_name[HCOMM_NAME_LEN];
        if (!moe_all_to_all_group_name.empty()) {
            std::memcpy(hcom_ep_name, moe_all_to_all_group_name.data(), moe_all_to_all_group_name.size() + 1);
        } else {
            HCCL_CHECK(HcclGetCommName(ep_comm, hcom_ep_name));
        }

#ifdef __DAV_C310__
        // 通信上下文
        EP_HOST_ASSERT_S(layered_context.defined(), "normal layered context", " is not initialized");
#else
        if (!layered_context.defined()) {
            layered_context = at::empty({1}, at::dtype(at::kInt).device(device));
        }
#endif
        const auto plan_layout = layered_plan_layout(max_bs, num_topk, num_experts, num_ranks, num_rdma_ranks, max_bs);
        auto int_options = at::dtype(at::kInt).device(device);
        auto recv_tokens_per_expert_i32 = at::empty({num_local_experts}, int_options);
        auto plan = at::empty({plan_layout.total}, int_options);
        auto expert_total = at::empty({1}, int_options);
        const int64_t epoch = static_cast<int64_t>(++layered_epoch);
        // EXEC_NPU_CMD 的 ConvertTypes 只接受左值，且按实参静态类型重建签名。这里用声明
        // 宽度一致的本地变量传参（尤其 int64 形参用 int64 左值），避免 32 位实参走栈时高位残留。
        const int32_t notify_rank_size = static_cast<int32_t>(num_ranks);
        const int32_t notify_rank_id = static_cast<int32_t>(rank);
        const int32_t notify_ranks_per_server = static_cast<int32_t>(num_nvl_ranks);
        const int32_t notify_moe_experts = static_cast<int32_t>(num_experts);
        const int32_t notify_slots_per_server = slots_per_server;
        const int32_t notify_hidden = static_cast<int32_t>(hidden);
        const int64_t notify_max_bs = max_bs;
        const int64_t notify_expert_alignment = static_cast<int64_t>(expert_alignment);
        EXEC_NPU_CMD(aclnnNotifyDispatchNormalLayered, layered_context, expert_ids, hcom_ep_name,
                     notify_rank_size, notify_rank_id, notify_ranks_per_server, notify_moe_experts,
                     notify_slots_per_server, epoch, notify_hidden, notify_max_bs, notify_expert_alignment,
                     recv_tokens_per_expert_i32, plan, expert_total);
        // 总接收token数量
        const int64_t actual_total = expert_total.to(at::kCPU).item<int32_t>();
        EP_HOST_ASSERT_S(actual_total >= 0, "normal layered notify", " returned a negative compact row count");
        const int64_t recv_rows = std::max<int64_t>(actual_total, 1);
        // 分配接收内存
        auto recv_x = at::empty({recv_rows, hidden}, x.options());
        auto recv_topk_idx_i32 = at::full({recv_rows, num_topk}, CamMoeLayered::INVALID_SLOT, int_options);
        auto recv_topk_weights = at::zeros({recv_rows, num_topk}, at::dtype(at::kFloat).device(device));
        const int64_t dispatch_ep_world = static_cast<int64_t>(num_ranks);
        const int64_t dispatch_ep_rank = static_cast<int64_t>(rank);
        const int64_t dispatch_moe_experts = num_experts;
        const int64_t dispatch_ranks_per_server = num_nvl_ranks;
        const int64_t dispatch_max_bs = max_bs;
        EXEC_NPU_CMD(aclnnCamMoeDispatchNormalLayered, layered_context, new_x, new_topk_weights, expert_ids, plan,
                     hcom_ep_name, dispatch_ep_world, dispatch_ep_rank, hcom_ep_name, dispatch_moe_experts,
                     dispatch_ranks_per_server, dispatch_max_bs, recv_x, recv_topk_idx_i32, recv_topk_weights);
        // 每专家接收token数
        auto counts_cpu = recv_tokens_per_expert_i32.to(at::kCPU);
        std::vector<int> compact_counts;
        const auto *count_ptr = counts_cpu.data_ptr<int32_t>();
        for (int local_expert = 0; local_expert < num_local_experts; ++local_expert) {
            compact_counts.emplace_back(count_ptr[local_expert]);
        }
        constexpr int32_t kLayeredHandleMagic = static_cast<int32_t>(0x4C48444CU);  // "LHDL"
        auto handle_marker = at::full({1}, kLayeredHandleMagic, int_options);
        auto recv_topk_idx = recv_topk_idx_i32.to(topk_idx->scalar_type());
        auto empty_scales = at::empty({0}, at::dtype(at::kFloat).device(device));
        auto empty_src_idx = at::empty({0}, int_options);
        EventHandle empty_event;
        return {recv_x,
                empty_scales,  // scale
                recv_topk_idx,
                recv_topk_weights,
                compact_counts,
                empty_src_idx,
                plan,
                plan.narrow(0, plan_layout.local_expert_count, num_local_experts),
                plan.narrow(0, plan_layout.local_expert_offset, num_local_experts),
                recv_tokens_per_expert_i32,
                handle_marker,
                empty_event};
    }
#endif

    // FP8 scales checks
    float *x_scales_ptr = nullptr;
    int num_scales = 0, scale_token_stride = 0, scale_hidden_stride = 0;
    if (x_scales.has_value()) {
        EP_HOST_ASSERT(new_x.element_size() == 1);
        EP_HOST_ASSERT(x_scales->scalar_type() == at::kFloat or x_scales->scalar_type() == at::kInt);
        EP_HOST_ASSERT(x_scales->dim() == 2);
        EP_HOST_ASSERT(x_scales->size(0) == num_tokens);
        num_scales = x_scales->dim() == 1 ? 1 : static_cast<int>(x_scales->size(1));
        x_scales_ptr = static_cast<float *>(x_scales->data_ptr());
        scale_token_stride = static_cast<int>(x_scales->stride(0));
        scale_hidden_stride = static_cast<int>(x_scales->stride(1));
    }

    // dispatch normal param
    int64_t tp_size = 1;
    int64_t tp_rank = 0;
    int64_t expertShardType = 0;
    int64_t sharedExpertNum = 1;
    int64_t sharedExpertRankNum = 0;
    int64_t expertTokenNumsType = 0;

    int64_t quant_mode = use_quant ? DYNAMIC_SCALES : NO_SCALES;
    int64_t global_bs = static_cast<int64_t>(MAX_BATCH_SIZE * num_ranks);
    at::Tensor xActiveMask = at::empty({1}, at::dtype(at::kInt).device(x.device()));
    auto expertTokenNums = at::zeros({1}, at::dtype(at::kLong).device(x.device()));
    auto epRecvCount = at::zeros({1}, at::dtype(at::kInt).device(x.device()));
    auto tpRecvCount = at::zeros({1}, at::dtype(at::kInt).device(x.device()));
    at::Tensor dispatch_wait_recv_cost_stats_out;
    auto recv_topk_idx = std::optional<at::Tensor>();
    auto recv_topk_weights = std::optional<at::Tensor>();
    // Wait streams
    std::optional<EventHandle> event;

    int64_t local_rank_size = A2_MAX_HCCS_PEERS;
    int32_t server_num = num_ranks / local_rank_size;
    int64_t local_rank_id = rank % local_rank_size;
    auto new_num_tokens_per_expert = num_tokens_per_expert.value();
    std::vector<int> num_recv_tokens_per_expert_list;
    // indicates the value type of the output num_recv_tokens_per_expert_list, with a range of [0, 1]
    // 0 means the prefix sum of the number of tokens received by each expert;
    // 1 means the number of tokens received by each expert (default)
    int expert_token_nums_type = get_value_from_env("MOE_EXPERT_TOKEN_NUMS_TYPE", 1);
    EP_HOST_ASSERT(expert_token_nums_type == 1 or expert_token_nums_type == 0);

    // Corresponding to the output data and length of the layout
    auto new_send_data = this->notify_send_data;
    int send_count = this->notify_send_data_size;

    auto send_data_offset = at::empty({num_experts}, at::dtype(at::kInt).device(x.device()));
    at::Tensor tmp_data =
        at::empty({send_count * num_ranks}, at::dtype(at::kInt).device(x.device()));  // 给notify算子用来临时存数的空间
    at::Tensor recv_data = at::empty({send_count * num_ranks}, at::dtype(at::kInt).device(x.device()));
    at::Tensor token_server_idx =
        at::empty({MAX_BATCH_SIZE, server_num}, at::dtype(at::kInt).device(x.device()));  // offset_outer
    at::Tensor token_unique_per_server = at::empty({server_num}, at::dtype(at::kInt).device(x.device()));
    at::Tensor ep_rank_token_cnt =
        at::empty({num_experts, num_ranks}, at::dtype(at::kInt).device(x.device()));  // 包含全局的
    // The number of tokens received by each expert on this rank, not a prefix sum
    at::Tensor recv_tokens_per_expert = at::empty({num_local_experts}, at::dtype(at::kLong).device(x.device()));
    at::Tensor src_offset_rank_token_idx =
        at::empty({num_experts, num_ranks, MAX_BATCH_SIZE}, at::dtype(at::kInt).device(x.device()));
    at::Tensor dst_offset_rank_token_idx =
        at::empty({num_experts, num_ranks, MAX_BATCH_SIZE}, at::dtype(at::kInt).device(x.device()));
    // The offsetInner for the current rank and the peer rank
    at::Tensor offset_inner = at::empty({2, MAX_BATCH_SIZE, num_experts}, at::dtype(at::kInt).device(x.device()));
    at::Tensor count_outer = at::empty({MAX_BATCH_SIZE}, at::dtype(at::kInt).device(x.device()));
    at::Tensor expand_idx = at::empty({MAX_BATCH_SIZE, num_experts}, at::dtype(at::kInt).device(x.device()));
    at::Tensor total_recv_token = torch::empty({1}, at::dtype(at::kInt).device(x.device()));

    // get ep name
    char hcom_ep_name[HCOMM_NAME_LEN];
    if (!moe_all_to_all_group_name.empty()) {
        std::memcpy(hcom_ep_name, moe_all_to_all_group_name.data(), moe_all_to_all_group_name.size() + 1);
    } else {
        HCCL_CHECK(HcclGetCommName(ep_comm, hcom_ep_name));
    }

    EXEC_NPU_CMD(aclnnNotifyDispatchA2, new_send_data, new_num_tokens_per_expert, tmp_data, send_count, num_tokens,
                 num_topk, num_experts,
                 hcom_ep_name,  // commGroup
                 num_ranks,     // rankSize
                 rank,          // rankId
                 local_rank_size, local_rank_id,
                 send_data_offset,  // A2 not use
                 recv_data, token_server_idx, token_unique_per_server, ep_rank_token_cnt, recv_tokens_per_expert,
                 src_offset_rank_token_idx, dst_offset_rank_token_idx, offset_inner, count_outer, expand_idx,
                 total_recv_token);

    int total_count = total_recv_token.item<int>();
    int num_recv_tokens = (total_count == 0) ? 1 : total_count;

    auto expandx_out = use_quant ? at::empty({num_recv_tokens, hidden}, at::dtype(at::kChar).device(x.device()))
                                 : at::empty({num_recv_tokens, hidden}, x.options());
    auto dynamic_scales_out = at::empty({num_recv_tokens}, at::dtype(at::kFloat).device(x.device()));
    auto expand_scales = at::empty({num_recv_tokens}, at::dtype(at::kFloat).device(x.device()));
    if (topk_idx.has_value()) {
        recv_topk_idx = at::empty({total_count, num_topk}, topk_idx->options());
        recv_topk_weights = at::empty({total_count, num_topk}, topk_weights->options());
    }

    EXEC_NPU_CMD(aclnnDispatchNormalA2, new_x, expert_ids, x_scales, xActiveMask, new_topk_weights, token_server_idx,
                 token_unique_per_server, ep_rank_token_cnt, src_offset_rank_token_idx, dst_offset_rank_token_idx,
                 hcom_ep_name, num_ranks, rank, num_experts, hcom_ep_name, tp_size, tp_rank, expertShardType,
                 sharedExpertNum, sharedExpertRankNum, quant_mode, global_bs, expertTokenNumsType, expandx_out,
                 dynamic_scales_out, expand_idx, expertTokenNums, epRecvCount, expand_scales,
                 dispatch_wait_recv_cost_stats_out);

    auto recv_token_per_exp_cpu = recv_tokens_per_expert.to(at::kCPU);
    auto recv_token_per_exp_ptr = recv_token_per_exp_cpu.data_ptr<int64_t>();

    int token_cnt = 0;
    for (int local_e = 0; local_e < num_local_experts; ++local_e) {
        int current_tokens = static_cast<int>(recv_token_per_exp_ptr[local_e]);
        token_cnt = (expert_token_nums_type == 0) ? token_cnt + current_tokens : current_tokens;
        num_recv_tokens_per_expert_list.emplace_back(token_cnt);
    }

    return {expandx_out,
            dynamic_scales_out,
            recv_topk_idx,
            recv_topk_weights,
            num_recv_tokens_per_expert_list,
            expand_idx,
            ep_rank_token_cnt,
            offset_inner,
            token_server_idx,
            count_outer,
            expand_scales,
            event};
}

std::tuple<torch::Tensor, std::optional<torch::Tensor>, std::optional<EventHandle>> Buffer::internode_combine(
    const torch::Tensor &x, const torch::Tensor &topk_idx, const std::optional<torch::Tensor> &topk_weights,
    const torch::Tensor &src_idx, const torch::Tensor &send_head, const torch::Tensor &offsetInner,
    const torch::Tensor &offsetOuter, const torch::Tensor &countOuter, const torch::Tensor &expand_scales)
{
#if DEEPEP_CANN_VERSION_NUM >= DEEPEP_LAYERED_MIN_CANN_VERSION
    if (layered_mode) {
        constexpr int32_t kLayeredHandleMagic = static_cast<int32_t>(0x4C48444CU);  // "LHDL"
        EP_HOST_ASSERT_S(expand_scales.numel() == 1 && expand_scales.scalar_type() == at::kInt &&
                             expand_scales.to(at::kCPU).item<int32_t>() == kLayeredHandleMagic,
                         "normal layered combine", " requires a layered dispatch handle");
        EP_HOST_ASSERT_S(send_head.dim() == 1 && send_head.numel() >= CamMoeLayered::HeaderElements(),
                         "normal layered combine", " layered plan ABI is invalid");
        auto plan_header_cpu = send_head.narrow(0, 0, CamMoeLayered::HeaderElements()).to(at::kCPU).contiguous();
        const auto *plan_header =
            reinterpret_cast<const CamMoeLayered::PlanHeader *>(plan_header_cpu.data_ptr<int32_t>());
        EP_HOST_ASSERT_S(
            plan_header->magic == CamMoeLayered::PLAN_MAGIC && plan_header->version == CamMoeLayered::PLAN_VERSION &&
                plan_header->worldSize == static_cast<uint32_t>(num_ranks) &&
                plan_header->rankId == static_cast<uint32_t>(rank) && plan_header->ranksPerServer == num_nvl_ranks,
            "normal layered combine", " layered plan topology differs from the current Buffer");
        EP_HOST_ASSERT_S(x.dim() == 2 && x.is_contiguous() && x.size(1) == plan_header->hiddenSize,
                         "normal layered combine", " expert output shape differs from layered dispatch");
        auto counts_cpu = countOuter.to(at::kCPU);
        int64_t expected_rows = 0;
        const auto *counts = counts_cpu.data_ptr<int32_t>();
        for (int64_t i = 0; i < countOuter.numel(); ++i) {
            EP_HOST_ASSERT_S(counts[i] >= 0, "normal layered combine", " received a negative expert row count");
            expected_rows += counts[i];
        }
        EP_HOST_ASSERT_S(x.size(0) == std::max<int64_t>(expected_rows, 1), "normal layered combine",
                         " expert output row count differs from compact layered receive layout");
        EP_HOST_ASSERT_S(topk_idx.dim() == 2 && topk_idx.size(0) == plan_header->bs, "normal layered combine",
                         " source token shape differs from layered dispatch");

        char hcom_ep_name[HCOMM_NAME_LEN];
        if (!moe_all_to_all_group_name.empty()) {
            std::memcpy(hcom_ep_name, moe_all_to_all_group_name.data(), moe_all_to_all_group_name.size() + 1);
        } else {
            HCCL_CHECK(HcclGetCommName(ep_comm, hcom_ep_name));
        }
        const int64_t owner_capacity = std::max<int64_t>(plan_header->globalCombineRows, 1);
#ifdef __DAV_C310__
        EP_HOST_ASSERT_S(layered_window_bytes > 0 &&
                             layered_window_bytes <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
                         "normal layered combine", " registered window capacity is invalid");
#endif
        auto combined_x = torch::empty({plan_header->bs, plan_header->hiddenSize}, x.options());
        const int64_t topk = topk_idx.size(1);
        const int64_t invocation_id = static_cast<int64_t>(++layered_combine_epoch);
        const int64_t window_capacity = static_cast<int64_t>(layered_window_bytes);
        // EXEC_NPU_CMD 的 ConvertTypes 只接受左值，且按实参静态类型重建签名。plan_header 的
        // bs/maxBs 是 uint32_t，用 int64 左值传入，避免 32 位实参走栈时高 4 字节残留脏值。
        const int64_t combine_moe_experts = static_cast<int64_t>(plan_header->expertNum);
        const int64_t combine_real_max_bs = static_cast<int64_t>(plan_header->bs);
        const int64_t combine_max_bs = static_cast<int64_t>(plan_header->maxBs);
        EXEC_NPU_CMD(aclnnCamMoeCombineNormalLayered, layered_context, x, send_head, hcom_ep_name,
                     num_ranks, rank, hcom_ep_name, combine_moe_experts, combine_real_max_bs,
                     round, per_round_tokens, num_nvl_ranks, topk, combine_max_bs,
                     owner_capacity, invocation_id, window_capacity, combined_x);
        auto empty_topk_weights = at::empty({0}, at::dtype(at::kFloat).device(x.device()));
        EventHandle empty_event;
        return {combined_x, empty_topk_weights, empty_event};
    }
#endif
    EP_HOST_ASSERT(x.dim() == 2 and x.is_contiguous());
    at::Tensor recv_x = x;
    at::Tensor expert_ids = topk_idx.to(at::kInt);
    // In the A2 implementation, the tensor is expanded from [bs, k] to [bs, num_expert].
    at::Tensor expand_idx = src_idx;
    // A2 needs global send counts, [num_expert, num_rank]
    at::Tensor ep_send_counts = send_head;
    auto device = x.device();

    const int num_tokens = topk_idx.size(0);
    const int num_topk = topk_idx.size(1);
    at::Tensor expert_scales = at::empty({1}, at::dtype(at::kFloat).device(x.device()));

    int64_t hidden = static_cast<int>(recv_x.size(1));
    at::Tensor tp_send_counts = at::empty({1}, at::dtype(at::kInt).device(device));
    int64_t tp_world_size = 1;
    int64_t tp_rankId = 0;
    int64_t moe_expert_number = send_head.size(0);
    int64_t global_bs = static_cast<int64_t>(MAX_BATCH_SIZE * num_ranks);

    // get ep & tp name
    char hcom_ep_name[HCOMM_NAME_LEN];
    if (!moe_all_to_all_group_name.empty()) {
        std::memcpy(hcom_ep_name, moe_all_to_all_group_name.data(), moe_all_to_all_group_name.size() + 1);
    } else {
        HCCL_CHECK(HcclGetCommName(ep_comm, hcom_ep_name));
    }

    // Combine data
    auto combined_x = torch::empty({topk_idx.size(0), hidden}, x.options());
    std::optional<torch::Tensor> recv_topk_weights;
    std::optional<EventHandle> event;
    at::Tensor x_active_mask, activation_scale, weight_scale, group_list;
    int64_t expert_shared_type = 0;
    int64_t out_dtype = 0;
    int64_t comm_quant_mode = 0;
    int64_t group_list_type = 0;
    at::Tensor combine_send_cost_stats_out;

    EXEC_NPU_CMD(aclnnMoeDistributeCombineA2, recv_x, expert_ids, expand_idx, ep_send_counts, expert_scales,
                 tp_send_counts, x_active_mask, activation_scale, weight_scale, group_list, expand_scales, offsetInner,
                 offsetOuter, countOuter, hcom_ep_name, num_ranks, rank, moe_expert_number, hcom_ep_name, tp_world_size,
                 tp_rankId, expert_shared_type, shared_expert_num, shared_expert_rank_num, global_bs, out_dtype,
                 comm_quant_mode, group_list_type, combined_x, combine_send_cost_stats_out);

    return {combined_x, recv_topk_weights, event};
}

std::tuple<at::Tensor, std::optional<at::Tensor>, at::Tensor, at::Tensor, at::Tensor, std::optional<EventHandle>,
           std::optional<std::function<void()>>>
Buffer::low_latency_dispatch(const at::Tensor &x, const at::Tensor &topk_idx,
                             const std::optional<at::Tensor> &cumulative_local_expert_recv_stats,
                             int64_t num_max_dispatch_tokens_per_rank, int64_t num_experts, bool use_fp8,
                             bool round_scale, bool use_ue8m0, bool use_mxfp4, bool async, bool return_recv_hook,
                             const std::string &quant_mode_name)
{
    EP_HOST_ASSERT(low_latency_mode);
    EP_HOST_ASSERT(num_max_dispatch_tokens_per_rank >= x.size(0));
    static_cast<void>(use_fp8);
    static_cast<void>(use_ue8m0);
    static_cast<void>(use_mxfp4);

    int64_t num_tokens = x.size(0), hidden = x.size(1);
    int64_t num_scales = hidden / 128, num_topk = topk_idx.size(1);
    EP_HOST_ASSERT(num_ranks > shared_expert_rank_num);
    EP_HOST_ASSERT(num_topk > 0);
    EP_HOST_ASSERT(num_max_dispatch_tokens_per_rank > 0);
    EP_HOST_ASSERT(num_max_dispatch_tokens_per_rank <= std::numeric_limits<int64_t>::max() / num_ranks);
    int32_t num_local_experts = num_experts / (num_ranks - shared_expert_rank_num);
    int64_t global_bs = num_max_dispatch_tokens_per_rank * num_ranks;
    int64_t num_max_tokens = 0;
    if (rank < shared_expert_rank_num) {
        num_max_tokens = global_bs / shared_expert_rank_num;
        num_local_experts = 1;
    } else {  // moe expert
        num_max_tokens = global_bs * std::min(num_topk, static_cast<int64_t>(num_local_experts));
    }
    EP_HOST_ASSERT(num_max_tokens <= std::numeric_limits<int64_t>::max() / 128);
    EP_HOST_ASSERT(num_tokens <= std::numeric_limits<int64_t>::max() / num_topk);
    int64_t max_size = std::max(num_tokens * num_topk, num_max_tokens * 128);
    const bool is_mxfp8_quant = quant_mode_name == "mx_fp8_e4m3" || quant_mode_name == "mx_fp8_e5m2";
    const bool is_mxfp4_quant = quant_mode_name == "mx_fp4_e2m1";
    const bool is_pertoken_fp8_quant = quant_mode_name == "pertoken_fp8_e4m3";

#ifndef __DAV_C310__
    const bool is_a5_only_quant = is_mxfp8_quant || is_mxfp4_quant || is_pertoken_fp8_quant;
    if (is_a5_only_quant) {
        EP_HOST_ASSERT_S(false, quant_mode_name, " is not supported on this device, please use int8 or bf16 instead.");
    }
#endif

    int64_t quant_mode = NO_SCALES;
    if (quant_mode_name == "int8") {
        quant_mode = DYNAMIC_SCALES;
    }
#ifdef __DAV_C310__
    else if (is_mxfp8_quant) {
        quant_mode = MXFP8_SCALES;
    } else if (is_mxfp4_quant) {
        quant_mode = MXFP4_SCALES;
    } else if (is_pertoken_fp8_quant) {
        quant_mode = PER_TOKEN_FP8_SCALES;
    }
#endif
    else {
        EP_HOST_ASSERT(quant_mode_name == "none");
    }
    // Allocate packed tensors
    auto device = x.device();
    at::Tensor packed_recv_x, packed_recv_x_scales;
    if (quant_mode == 0) {
        packed_recv_x = at::empty({num_max_tokens, hidden}, at::dtype(at::kBFloat16).device(device));
        packed_recv_x_scales = at::empty({1}, at::dtype(at::kFloat).device(device));
    } else if (quant_mode == 2) {
        packed_recv_x = at::empty({num_max_tokens, hidden}, at::dtype(at::kChar).device(device));
        packed_recv_x_scales = at::empty({num_max_tokens}, at::dtype(at::kFloat).device(device));
    }
#ifdef __DAV_C310__
    else if (quant_mode == PER_TOKEN_FP8_SCALES) {  // per-token fp8_e4m3
        packed_recv_x = at::empty({num_max_tokens, hidden}, at::dtype(at::kFloat8_e4m3fn).device(device));
        packed_recv_x_scales = at::empty({num_max_tokens}, at::dtype(at::kFloat).device(device));
    } else if (quant_mode == 3) {  // MXFP8
        packed_recv_x = quant_mode_name == "mx_fp8_e5m2"
                            ? at::empty({num_max_tokens, hidden}, at::dtype(at::kFloat8_e5m2).device(device))
                            : at::empty({num_max_tokens, hidden}, at::dtype(at::kFloat8_e4m3fn).device(device));
        packed_recv_x_scales =
            at::empty({num_max_tokens * hidden / MX_BLOCK_SIZE}, at::dtype(at::kFloat8_e8m0fnu).device(device));
    } else if (quant_mode == 4) {  // fp4_e2m1
        packed_recv_x =
            at::empty({num_max_tokens, hidden / MXFP4_HALF}, at::dtype(at::kFloat4_e2m1fn_x2).device(device));
        packed_recv_x_scales =
            at::empty({num_max_tokens * hidden / MX_BLOCK_SIZE}, at::dtype(at::kFloat8_e8m0fnu).device(device));
    }
#endif

    auto expandIdx = at::empty({max_size}, at::dtype(at::kInt).device(device));
    int32_t server_num = num_ranks / LOCAL_RANK_SIZE;
    at::Tensor ep_recv_count =
        at::empty({num_local_experts * num_ranks}, at::dtype(at::kInt).device(device));  // A2 non-layered / A3
    auto tp_recv_count = at::empty({1}, at::dtype(at::kInt).device(device));
    auto packed_recv_count = at::empty({num_local_experts}, at::dtype(at::kLong).device(device));
    at::Tensor scales;
    at::Tensor active_mask;
    int enable_neg_one = get_value_from_env("MOE_ENABLE_TOPK_NEG_ONE", 0);
    int64_t tp_size = 1;
    int64_t tp_rank = 0;
    int64_t expert_shard_type = 0;
    int outType = get_value_from_env("MOE_EXPERT_TOKEN_NUMS_TYPE", 1);
    int isCcu = get_value_from_env("MOE_ENABLE_CCU", 0);
    char *comm_alg;
    int64_t expert_token_nums_type = outType;

    // get ep & tp name
    char hcom_ep_name[HCOMM_NAME_LEN];
    if (!moe_all_to_all_group_name.empty()) {
        std::memcpy(hcom_ep_name, moe_all_to_all_group_name.data(), moe_all_to_all_group_name.size() + 1);
    } else {
        HCCL_CHECK(HcclGetCommName(ep_comm, hcom_ep_name));
    }
    char hcom_tp_name[HCOMM_NAME_LEN] = {0};
    // Wait streams
    std::optional<EventHandle> event;
    bool isLayered = false;

    if (soc_version == op::SocVersion::ASCEND910B) {
        const char *hcclIntraPcieEnable = getenv("HCCL_INTRA_PCIE_ENABLE");
        const char *hcclIntraRoceEnable = getenv("HCCL_INTRA_ROCE_ENABLE");
        if (hcclIntraPcieEnable != nullptr && hcclIntraRoceEnable != nullptr && strcmp(hcclIntraPcieEnable, "1") == 0 &&
            strcmp(hcclIntraRoceEnable, "0") == 0) {  // A2 layered
            isLayered = true;
            int64_t recv_count_tensor_size = num_experts + 2 * global_bs * num_topk * server_num;
            ep_recv_count = at::empty({recv_count_tensor_size}, at::dtype(at::kInt).device(device));
        }
    }

    if (soc_version == op::SocVersion::ASCEND910B) {
        comm_alg = "fullmesh";
    } else if (isCcu == 1) {
        comm_alg = "ccu";
    } else {
        comm_alg = "fullmesh_v1";
    }

    if (enable_neg_one) {
        EP_HOST_ASSERT(isLayered == false);
        active_mask = (topk_idx >= 0).to(torch::kBool);
    }
    EXEC_NPU_CMD(aclnnMoeLowLatencyDispatchV2,
                 x,                       // x
                 topk_idx,                // expertIds
                 scales,                  // scalesOptional
                 active_mask,             // xActiveMaskOptional
                 hcom_ep_name,            // groupEp
                 num_ranks,               // epWorldSize
                 rank,                    // epRankId
                 num_experts,             // moeExpertNum
                 hcom_tp_name,            // groupTp
                 tp_size,                 // tpWorldSize
                 tp_rank,                 // tpRankId
                 expert_shard_type,       // expert_shard_type
                 shared_expert_num,       // shared_expert_num
                 shared_expert_rank_num,  // shared_expert_rank_num
                 quant_mode,
                 global_bs,               // global_bs
                 expert_token_nums_type,  // expert_token_nums_type
                 comm_alg,
                 packed_recv_x,         // expandXOut
                 packed_recv_x_scales,  // dynamicScalesOut
                 expandIdx,             // assistInfoForCombineOut
                 packed_recv_count,     // expertTokenNumsOut
                 ep_recv_count,         // epRecvCountsOut
                 tp_recv_count);        // tpRecvCountsOut

    // Return values
    return {packed_recv_x, packed_recv_x_scales,        packed_recv_count, expandIdx, ep_recv_count,
            event,         std::function<void()>([] {})};
}

std::tuple<at::Tensor, std::optional<EventHandle>, std::optional<std::function<void()>>> Buffer::low_latency_combine(
    const at::Tensor &x, const at::Tensor &topk_idx, const at::Tensor &topk_weights, const at::Tensor &src_info,
    const at::Tensor &layout_range, int64_t num_max_dispatch_tokens_per_rank, int64_t num_experts,
    const at::Tensor &packed_recv_count, bool zero_copy, bool async, bool return_recv_hook,
    const std::optional<at::Tensor> &out, bool use_mxfp8)
{
    // Tensor checks
    EP_HOST_ASSERT(x.dim() == 2 and x.is_contiguous() and x.scalar_type() == at::kBFloat16);
    EP_HOST_ASSERT(num_max_dispatch_tokens_per_rank >= topk_idx.size(0));

    // get ep & tp name
    char hcom_ep_name[HCOMM_NAME_LEN];
    if (!moe_all_to_all_group_name.empty()) {
        std::memcpy(hcom_ep_name, moe_all_to_all_group_name.data(), moe_all_to_all_group_name.size() + 1);
    } else {
        HCCL_CHECK(HcclGetCommName(ep_comm, hcom_ep_name));
    }
    char hcom_tp_name[HCOMM_NAME_LEN] = {0};

    auto device = x.device();
    at::Tensor expand_x = x;
    at::Tensor expert_ids = topk_idx;
    at::Tensor expand_idx = src_info;  // handle[0] = src_info
    at::Tensor ep_send_counts = layout_range;
    at::Tensor expert_scales = topk_weights;
    at::Tensor tp_send_counts = at::empty({1}, at::dtype(at::kInt).device(device));
    at::Tensor x_active_mask, activation_scale, weight_scale, group_list, expand_scales;
    int enable_neg_one = get_value_from_env("MOE_ENABLE_TOPK_NEG_ONE", 0);
    int isCcu = get_value_from_env("MOE_ENABLE_CCU", 0);
    int64_t tp_world_size = 1;
    int64_t tp_rankId = 0;
    int64_t expert_shared_type = 0;
    int64_t global_bs = num_max_dispatch_tokens_per_rank * num_ranks;
    int64_t out_dtype = 0;
    constexpr int64_t MXFP8_E4M3_COMM_QUANT = 3;
    int64_t comm_quant_mode = use_mxfp8 ? MXFP8_E4M3_COMM_QUANT : 0;
    int64_t group_list_type = 0;
    bool isLayered = false;
    char *comm_alg;
    at::Tensor combine_send_cost_stats_out;

    auto num_combined_tokens = static_cast<int>(topk_weights.size(0));
    auto hidden = static_cast<int>(x.size(1));
    at::Tensor shared_expert_x{nullptr};
    at::Tensor combined_x = at::empty({num_combined_tokens, hidden}, x.options());
    std::optional<EventHandle> event;
    if (soc_version == op::SocVersion::ASCEND910B) {
        const char *hcclIntraPcieEnable = getenv("HCCL_INTRA_PCIE_ENABLE");
        const char *hcclIntraRoceEnable = getenv("HCCL_INTRA_ROCE_ENABLE");
        if (hcclIntraPcieEnable != nullptr && hcclIntraRoceEnable != nullptr && strcmp(hcclIntraPcieEnable, "1") == 0 &&
            strcmp(hcclIntraRoceEnable, "0") == 0) {  // A2 layered
            isLayered = true;
        }
    }

    if (soc_version == op::SocVersion::ASCEND910B) {
        comm_alg = "fullmesh";
    } else if (isCcu == 1) {
        comm_alg = "ccu";
    } else {
        comm_alg = "fullmesh_v1";
    }

    if (enable_neg_one) {
        EP_HOST_ASSERT(isLayered == false);
        x_active_mask = (expert_ids >= 0).to(torch::kBool);
    }
    EXEC_NPU_CMD(aclnnMoeLowLatencyCombineV2, expand_x, expert_ids, expand_idx, ep_send_counts, expert_scales,
                 tp_send_counts, x_active_mask, activation_scale, weight_scale, group_list, expand_scales,
                 shared_expert_x, hcom_ep_name, num_ranks, rank, num_experts, hcom_tp_name, tp_world_size, tp_rankId,
                 expert_shared_type, shared_expert_num, shared_expert_rank_num, global_bs, out_dtype, comm_quant_mode,
                 group_list_type, comm_alg, combined_x, combine_send_cost_stats_out);

    return {combined_x, event, std::function<void()>([] {})};
}

std::vector<at::Tensor> Buffer::fused_deep_moe(
    const at::Tensor &x, const at::Tensor &expert_ids, const at::Tensor &gmm1_permuted_weight,
    const at::Tensor &gmm1_permuted_weight_scale, const at::Tensor &gmm2_weight, const at::Tensor &gmm2_weight_scale,
    const at::Tensor &expert_scales_optional, int64_t num_max_dispatch_tokens_per_rank, int64_t num_experts,
    int quant_mode, bool profile_enable, const std::optional<std::string> &activation, std::optional<double> beta,
    std::optional<double> linear_beta)
{
    EP_HOST_ASSERT(x.dim() == 2);
    EP_HOST_ASSERT(expert_ids.dim() == 2);
    EP_HOST_ASSERT(expert_scales_optional.dim() == 2);
    EP_HOST_ASSERT(x.size(0) == expert_ids.size(0));
    EP_HOST_ASSERT(expert_ids.sizes() == expert_scales_optional.sizes());
#if !defined(DEEPEP_USE_MX_FUSED_MOE)
    EP_HOST_ASSERT_S(quant_mode == FUSED_DEEP_MOE_NO_QUANT || quant_mode == FUSED_DEEP_MOE_INT8_QUANT,
                     "fused_deep_moe only supports quant_mode 0 (BF16) or 1 (INT8), got ", quant_mode);
#endif
    const int64_t quant_mode_i64 = static_cast<int64_t>(quant_mode);
    TORCH_CHECK(activation == "swiglu" || activation == "situ", "activation must be 'swiglu' or 'situ', got '",
                activation.value_or("None"), "'");
    const int64_t activation_type_i64 =
        activation == "situ" ? FUSED_DEEP_MOE_ACTIVATION_SITU : FUSED_DEEP_MOE_ACTIVATION_SWIGLU;
    const double beta_value = beta.value_or(4.0);
    if (activation_type_i64 == FUSED_DEEP_MOE_ACTIVATION_SITU) {
        TORCH_CHECK(beta_value > 0.0, "beta must be > 0 for SiTU, got ", beta_value);
        TORCH_CHECK(!linear_beta.has_value() || *linear_beta > 0.0,
                    "linear_beta must be > 0 when provided for SiTU, got ",
                    linear_beta.has_value() ? *linear_beta : 0.0);
    }
    const double linear_beta_value = linear_beta.value_or(0.0);
#if !defined(DEEPEP_USE_MX_FUSED_MOE)
    TORCH_CHECK(activation_type_i64 != FUSED_DEEP_MOE_ACTIVATION_SITU,
                "SiTU requires the Ascend 950 fused_deep_moe kernel; the current fused_deep_moe kernel only supports "
                "SwiGLU");
#endif

    char hcom_ep_name[128];
    if (!moe_all_to_all_group_name.empty()) {
        std::memcpy(hcom_ep_name, moe_all_to_all_group_name.data(), moe_all_to_all_group_name.size() + 1);
    } else {
        HCCL_CHECK(HcclGetCommName(ep_comm, hcom_ep_name));
    }

    auto x_shape = x.sizes();
    int64_t h = x_shape[1];
    int64_t bs = expert_ids.size(0);

#if defined(DEEPEP_USE_MX_FUSED_MOE)
    const int64_t capacity = num_max_dispatch_tokens_per_rank;
    TORCH_CHECK(capacity >= bs,
                "num_max_dispatch_tokens_per_rank must be greater than or equal to the local token count, got ",
                capacity, " < ", bs);
    const int64_t global_bs = capacity * num_ranks;

    at::Tensor x_padded = x;
    at::Tensor expert_ids_padded = expert_ids;
    at::Tensor expert_scales_padded = expert_scales_optional;
    const bool use_x_active_mask = capacity > bs;
    at::Tensor x_active_mask;
    if (use_x_active_mask) {
        x_padded = at::zeros({capacity, h}, x.options());
        x_padded.narrow(0, 0, bs).copy_(x);

        expert_ids_padded = at::zeros({capacity, expert_ids.size(1)}, expert_ids.options());
        expert_ids_padded.narrow(0, 0, bs).copy_(expert_ids);

        expert_scales_padded = at::zeros({capacity, expert_scales_optional.size(1)}, expert_scales_optional.options());
        expert_scales_padded.narrow(0, 0, bs).copy_(expert_scales_optional);

        x_active_mask = at::zeros({capacity}, x.options().dtype(at::kBool));
        x_active_mask.narrow(0, 0, bs).fill_(true);
    }

    std::vector<at::Tensor> gmm1_weight_storage{gmm1_permuted_weight};
    std::vector<at::Tensor> gmm1_scale_storage{gmm1_permuted_weight_scale};
    std::vector<at::Tensor> gmm2_weight_storage{gmm2_weight};
    std::vector<at::Tensor> gmm2_scale_storage{gmm2_weight_scale};
    at::TensorList gmm1_weight_list(gmm1_weight_storage);
    at::TensorList gmm1_scale_list(gmm1_scale_storage);
    at::TensorList gmm2_weight_list(gmm2_weight_storage);
    at::TensorList gmm2_scale_list(gmm2_scale_storage);
    at::Tensor output = at::empty({capacity, h}, x.options());
    at::Tensor share_output = at::empty({capacity, h}, x.options());
    int64_t num_local_experts = num_experts / num_ranks;
    at::Tensor expert_token_nums = at::empty({num_local_experts}, x.options().dtype(at::kLong));
    auto profile_ctx = profiling::fused_deep_moe_a5::PrepareLaunch(num_experts, num_ranks, profile_enable);
    bool use_profile = profile_ctx.enabled;
    int64_t profile_enable_i64 = static_cast<int64_t>(use_profile);
    const at::Tensor *profile_buffer_ptr = profile_ctx.profileBuffer;
    int64_t profile_buffer_bytes_i64 = profile_ctx.profileBufferBytes;
    int64_t profile_launch_id_i64 = profile_ctx.launchId;

    if (use_profile) {
        TORCH_CHECK(profile_buffer_ptr != nullptr, "FusedDeepMoe profiling requires a valid profile buffer.");
        if (use_x_active_mask) {
            EXEC_NPU_CMD(aclnnFusedDeepMoe, x_padded, expert_ids_padded, gmm1_weight_list, gmm1_scale_list,
                         gmm2_weight_list, gmm2_scale_list, expert_scales_padded,
                         static_cast<const std::nullptr_t &>(nullptr), static_cast<const std::nullptr_t &>(nullptr),
                         static_cast<const std::nullptr_t &>(nullptr), static_cast<const std::nullptr_t &>(nullptr),
                         static_cast<const std::nullptr_t &>(nullptr), static_cast<const std::nullptr_t &>(nullptr),
                         x_active_mask, *profile_buffer_ptr, hcom_ep_name, num_ranks, rank, num_experts, quant_mode_i64,
                         global_bs, activation_type_i64, beta_value, linear_beta_value, profile_enable_i64,
                         profile_buffer_bytes_i64, profile_launch_id_i64, output, share_output, expert_token_nums);
        } else {
            EXEC_NPU_CMD(aclnnFusedDeepMoe, x_padded, expert_ids_padded, gmm1_weight_list, gmm1_scale_list,
                         gmm2_weight_list, gmm2_scale_list, expert_scales_padded,
                         static_cast<const std::nullptr_t &>(nullptr), static_cast<const std::nullptr_t &>(nullptr),
                         static_cast<const std::nullptr_t &>(nullptr), static_cast<const std::nullptr_t &>(nullptr),
                         static_cast<const std::nullptr_t &>(nullptr), static_cast<const std::nullptr_t &>(nullptr),
                         static_cast<const std::nullptr_t &>(nullptr), *profile_buffer_ptr, hcom_ep_name, num_ranks,
                         rank, num_experts, quant_mode_i64, global_bs, activation_type_i64, beta_value,
                         linear_beta_value, profile_enable_i64, profile_buffer_bytes_i64, profile_launch_id_i64, output,
                         share_output, expert_token_nums);
        }
        profiling::fused_deep_moe_a5::CompleteLaunch(profile_ctx, rank);
    } else {
        if (use_x_active_mask) {
            EXEC_NPU_CMD(aclnnFusedDeepMoe, x_padded, expert_ids_padded, gmm1_weight_list, gmm1_scale_list,
                         gmm2_weight_list, gmm2_scale_list, expert_scales_padded,
                         static_cast<const std::nullptr_t &>(nullptr), static_cast<const std::nullptr_t &>(nullptr),
                         static_cast<const std::nullptr_t &>(nullptr), static_cast<const std::nullptr_t &>(nullptr),
                         static_cast<const std::nullptr_t &>(nullptr), static_cast<const std::nullptr_t &>(nullptr),
                         x_active_mask, static_cast<const std::nullptr_t &>(nullptr), hcom_ep_name, num_ranks, rank,
                         num_experts, quant_mode_i64, global_bs, activation_type_i64, beta_value, linear_beta_value,
                         profile_enable_i64, profile_buffer_bytes_i64, profile_launch_id_i64, output, share_output,
                         expert_token_nums);
        } else {
            EXEC_NPU_CMD(aclnnFusedDeepMoe, x_padded, expert_ids_padded, gmm1_weight_list, gmm1_scale_list,
                         gmm2_weight_list, gmm2_scale_list, expert_scales_padded,
                         static_cast<const std::nullptr_t &>(nullptr), static_cast<const std::nullptr_t &>(nullptr),
                         static_cast<const std::nullptr_t &>(nullptr), static_cast<const std::nullptr_t &>(nullptr),
                         static_cast<const std::nullptr_t &>(nullptr), static_cast<const std::nullptr_t &>(nullptr),
                         static_cast<const std::nullptr_t &>(nullptr), static_cast<const std::nullptr_t &>(nullptr),
                         hcom_ep_name, num_ranks, rank, num_experts, quant_mode_i64, global_bs, activation_type_i64,
                         beta_value, linear_beta_value, profile_enable_i64, profile_buffer_bytes_i64,
                         profile_launch_id_i64, output, share_output, expert_token_nums);
        }
    }

    if (use_x_active_mask) {
        output = output.narrow(0, 0, bs);
    }

    return {output, expert_token_nums.to(expert_ids.scalar_type())};
#else
    int64_t global_bs = std::max(expert_ids.size(0), num_max_dispatch_tokens_per_rank) * num_ranks;
    at::Tensor output = at::empty({bs, h}, x.options());
    auto gmm1_permuted_weight_scale_f32 = gmm1_permuted_weight_scale.to(at::kFloat);
    auto gmm2_weight_scale_f32 = gmm2_weight_scale.to(at::kFloat);

    bool is_shared_expert = (rank < shared_expert_rank_num);
    int64_t num_local_experts = is_shared_expert ? 1 : num_experts / (num_ranks - shared_expert_rank_num);
    at::Tensor ep_recv_count = at::empty({num_local_experts * num_ranks}, expert_ids.options());

    EXEC_NPU_CMD(aclnnFusedDeepMoe,
                 // input
                 x, expert_ids, gmm1_permuted_weight, gmm1_permuted_weight_scale_f32, gmm2_weight,
                 gmm2_weight_scale_f32, static_cast<const std::nullptr_t &>(nullptr), expert_scales_optional,
                 // attr
                 hcom_ep_name, num_ranks, rank, num_experts, shared_expert_num, shared_expert_rank_num, quant_mode_i64,
                 global_bs,
                 // output
                 output, ep_recv_count);

    return {output, ep_recv_count};
#endif
}

void Buffer::begin_profile(int64_t num_profile_skip_launches, int64_t num_profile_active_launches,
                           const std::string &profile_trace_dir)
{
    profiling::runtime::BeginSession(num_profile_skip_launches, num_profile_active_launches, profile_trace_dir,
                                     num_ranks);
    profiling::runtime::CaptureSessionBeginAnchor(rank);
}

void Buffer::end_profile()
{
    if (!profiling::runtime::IsSessionActive()) {
        return;
    }
    profiling::runtime::CaptureSessionEndAnchor(rank);
    profiling::runtime::EndSession(rank);
}

std::vector<at::Tensor> Buffer::dispatch_ffn_combine(const at::Tensor &x, const at::Tensor &expert_ids,
                                                     const at::Tensor &weight1, const at::Tensor &scale1,
                                                     const at::Tensor &weight2, const at::Tensor &scale2,
                                                     const at::Tensor &expert_scales, int64_t max_output_size,
                                                     int64_t num_experts, int quant_mode) const
{
    EP_HOST_ASSERT(expert_ids.dim() == 2);
    EP_HOST_ASSERT(expert_scales.dim() == 2);
    EP_HOST_ASSERT(max_output_size > 0);

    char hcom_ep_name[128];
    if (!moe_all_to_all_group_name.empty()) {
        std::memcpy(hcom_ep_name, moe_all_to_all_group_name.data(), moe_all_to_all_group_name.size() + 1);
    } else {
        HCCL_CHECK(HcclGetCommName(ep_comm, hcom_ep_name));
    }

    int h = x.size(1);
    int bs = expert_ids.size(0);
    at::Tensor output = at::empty({bs, h}, x.options());

    int64_t num_local_experts = num_experts / num_ranks;
    at::Tensor expert_token_nums = at::empty({num_local_experts}, expert_ids.options());

    bool is_int8 = weight1.scalar_type() == at::ScalarType::Char;
    if (is_int8) {
        EXEC_NPU_CMD(aclnnDispatchFFNCombine, x, weight1, weight2, expert_ids, scale1, scale2, expert_scales,
                     hcom_ep_name, num_ranks, rank, max_output_size, output, expert_token_nums);
    } else {
        // TODO: Implement aclnnDispatchFFNCombineBF16 when available
        EP_HOST_ASSERT_S(false, "BF16 mode not yet supported for dispatch_ffn_combine");
    }
    return {output, expert_token_nums};
}
}  // namespace deep_ep
