// SPDX-License-Identifier: Apache-2.0
#include "aclnn_runtime.h"
#include "aclnn_sgl_mega_moe.h"
#include "acl_holders.h"

#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include <torch_npu/csrc/aten/NPUNativeFunctions.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {
constexpr int64_t kGeDtypeUndefined = 28;
constexpr int64_t kInt4PerInt32 = 8;
constexpr size_t kMaxSharedExpertsArch22 = 2;

aclDataType to_acl_dtype(at::ScalarType dtype)
{
    switch (dtype) {
        case at::kBFloat16:
            return ACL_BF16;
        case at::kHalf:
            return ACL_FLOAT16;
        case at::kFloat:
            return ACL_FLOAT;
        case at::kChar:
            return ACL_INT8;
        case at::kInt:
            return ACL_INT32;
        case at::kLong:
            return ACL_UINT64;
        default:
            TORCH_CHECK(false, "MegaMoE unsupported tensor dtype: ", dtype);
    }
}

using sgl_mega_moe_arch22::AclTensorPtr;
using sgl_mega_moe_arch22::TensorListHolder;

AclTensorPtr tensor_desc(const at::Tensor &tensor, aclDataType dtype, aclFormat format,
                         const std::vector<int64_t> &storage_sizes)
{
    auto *desc = aclCreateTensor(tensor.sizes().data(), tensor.dim(), dtype, tensor.strides().data(),
                                 tensor.storage_offset(), format, storage_sizes.data(), storage_sizes.size(),
                                 const_cast<void *>(tensor.storage().data()));
    TORCH_CHECK(desc != nullptr, "MegaMoE aclCreateTensor failed: ", aclGetRecentErrMsg());
    return AclTensorPtr(desc);
}

AclTensorPtr nd_desc(const at::Tensor &tensor, aclDataType dtype)
{
    return tensor_desc(tensor, dtype, ACL_FORMAT_ND, tensor.sizes().vec());
}

AclTensorPtr weight_desc(const at::Tensor &tensor, bool packed_int4)
{
    TORCH_CHECK(tensor.defined() && tensor.device().type() == c10::DeviceType::PrivateUse1,
                "MegaMoE weights must be defined NPU tensors");
    TORCH_CHECK(tensor.dim() > 0 && tensor.is_contiguous(), "MegaMoE weights must be contiguous");
    if (packed_int4) {
        TORCH_CHECK(tensor.scalar_type() == at::kInt, "arch22 packed INT4 weights must use INT32 storage");
        TORCH_CHECK(at_npu::native::get_npu_format(tensor) == ACL_FORMAT_FRACTAL_NZ,
                    "arch22 packed INT4 weights must use FRACTAL_NZ");
        auto shape = tensor.sizes().vec();
        shape.back() *= kInt4PerInt32;
        std::vector<int64_t> strides(shape.size(), 1);
        for (size_t i = shape.size() - 1; i > 0; --i) {
            strides[i - 1] = strides[i] * shape[i];
        }
        auto *desc = aclCreateTensor(shape.data(), shape.size(), ACL_INT4, strides.data(), tensor.storage_offset(),
                                     ACL_FORMAT_FRACTAL_NZ, shape.data(), shape.size(),
                                     const_cast<void *>(tensor.storage().data()));
        TORCH_CHECK(desc != nullptr, "MegaMoE packed INT4 descriptor failed: ", aclGetRecentErrMsg());
        return AclTensorPtr(desc);
    }
    const auto format = static_cast<aclFormat>(at_npu::native::get_npu_format(tensor));
    return tensor_desc(tensor, to_acl_dtype(tensor.scalar_type()), format,
                       at_npu::native::get_npu_storage_sizes(tensor));
}

std::pair<aclDataType, aclFormat> weight_dtype_format(const at::Tensor &tensor, bool packed_int4)
{
    if (packed_int4) {
        return {ACL_INT4, ACL_FORMAT_FRACTAL_NZ};
    }
    return {to_acl_dtype(tensor.scalar_type()), static_cast<aclFormat>(at_npu::native::get_npu_format(tensor))};
}

TensorListHolder weight_list(const std::vector<at::Tensor> &tensors, bool packed_int4,
                             aclDataType placeholder_dtype = ACL_INT8,
                             aclFormat placeholder_format = ACL_FORMAT_FRACTAL_NZ)
{
    return TensorListHolder(tensors, placeholder_dtype, placeholder_format,
                            [&](const at::Tensor &tensor) { return weight_desc(tensor, packed_int4); });
}

TensorListHolder nd_list(const std::vector<at::Tensor> &tensors, at::ScalarType expected_dtype, aclDataType dtype)
{
    return TensorListHolder(tensors, dtype, ACL_FORMAT_ND, [dtype, expected_dtype](const at::Tensor &tensor) {
        TORCH_CHECK(tensor.defined() && tensor.device().type() == c10::DeviceType::PrivateUse1,
                    "MegaMoE tensor list entries must be defined NPU tensors");
        TORCH_CHECK(tensor.scalar_type() == expected_dtype, "MegaMoE tensor list entry dtype mismatch: expected ",
                    expected_dtype, ", got ", tensor.scalar_type());
        return nd_desc(tensor, dtype);
    });
}

TensorListHolder scale_list(const std::vector<at::Tensor> &tensors)
{
    return TensorListHolder(tensors, ACL_UINT64, ACL_FORMAT_ND, [](const at::Tensor &tensor) {
        TORCH_CHECK(tensor.defined() && tensor.device().type() == c10::DeviceType::PrivateUse1,
                    "MegaMoE scale tensors must be defined NPU tensors");
        TORCH_CHECK(tensor.scalar_type() == at::kLong || tensor.scalar_type() == at::kUInt64,
                    "MegaMoE scale tensors must be int64 or uint64, got ", tensor.scalar_type());
        return nd_desc(tensor, ACL_UINT64);
    });
}

using InitHugeMemFn = int (*)(void *, bool);
using HugeMemFn = void (*)(void *, bool);

struct HugeMemGuard {
    HugeMemFn uninit = nullptr;
    HugeMemFn release = nullptr;

    HugeMemGuard()
    {
        auto *init = reinterpret_cast<InitHugeMemFn>(sgl_cann::try_op_api_symbol("InitHugeMemThreadLocal"));
        uninit = reinterpret_cast<HugeMemFn>(sgl_cann::try_op_api_symbol("UnInitHugeMemThreadLocal"));
        release = reinterpret_cast<HugeMemFn>(sgl_cann::try_op_api_symbol("ReleaseHugeMem"));
        if (init != nullptr) {
            init(nullptr, false);
        }
    }

    ~HugeMemGuard()
    {
        if (uninit != nullptr) {
            uninit(nullptr, false);
        }
    }

    HugeMemGuard(const HugeMemGuard &) = delete;
    HugeMemGuard &operator=(const HugeMemGuard &) = delete;
};

const std::vector<at::Tensor> &or_empty(const c10::optional<std::vector<at::Tensor>> &opt)
{
    static const std::vector<at::Tensor> kEmpty;
    return opt.has_value() ? opt.value() : kEmpty;
}

std::shared_ptr<aclTensor> optional_desc(const c10::optional<at::Tensor> &opt, aclDataType dtype)
{
    if (!opt.has_value() || !opt->defined()) {
        return {};
    }
    return nd_desc(opt.value(), dtype);
}

std::vector<float> checked_activation_params(const std::string &activation, const std::vector<double> &params)
{
    TORCH_CHECK(
        activation == "swiglu" || activation == "swiglustep" || activation == "swigluoai" || activation == "situglu",
        "MegaMoE arch22 unsupported activation: ", activation);
    TORCH_CHECK(!params.empty(), "MegaMoE activation_params must be normalized by the Python wrapper");
    std::vector<float> values;
    values.reserve(params.size());
    for (double value : params) {
        TORCH_CHECK(std::isfinite(value), "MegaMoE activation_params must be finite");
        values.push_back(static_cast<float>(value));
    }
    return values;
}

std::tuple<at::Tensor, at::Tensor> sgl_mega_moe(
    const at::Tensor &context, const at::Tensor &x, const at::Tensor &topk_ids, const at::Tensor &topk_weights,
    const std::vector<at::Tensor> &weight1, const std::vector<at::Tensor> &weight2, int64_t moe_expert_num,
    int64_t ep_world_size, int64_t ccl_buffer_size, const c10::optional<std::vector<at::Tensor>> &weight_scales1,
    const c10::optional<std::vector<at::Tensor>> &weight_scales2, const c10::optional<std::vector<at::Tensor>> &bias1,
    const c10::optional<std::vector<at::Tensor>> &bias2, const c10::optional<at::Tensor> &x_active_mask,
    const c10::optional<std::vector<at::Tensor>> &shared_weight1,
    const c10::optional<std::vector<at::Tensor>> &shared_weight2,
    const c10::optional<std::vector<at::Tensor>> &shared_weight_scales1,
    const c10::optional<std::vector<at::Tensor>> &shared_weight_scales2,
    const c10::optional<std::vector<at::Tensor>> &shared_bias1,
    const c10::optional<std::vector<at::Tensor>> &shared_bias2, const c10::optional<at::Tensor> &mask_buffer,
    int64_t max_recv_token_num, int64_t dispatch_quant_mode, int64_t combine_quant_mode, const std::string &comm_alg,
    int64_t num_max_tokens_per_rank, const std::string &activation, double activation_clamp,
    const c10::optional<std::vector<double>> &activation_params, int64_t topo_type, int64_t rank_num_per_server,
    int64_t topk_weights_type, int64_t combine_comm_mode, int64_t dispatch_quant_out_dtype,
    int64_t shared_expert_quant_out_dtype)
{
    (void)activation_clamp;
    const char *soc_name = aclrtGetSocName();
    TORCH_CHECK(soc_name != nullptr && (std::string(soc_name).find("Ascend910B") != std::string::npos ||
                                        std::string(soc_name).find("Ascend910_93") != std::string::npos),
                "mega_moe_arch22 requires Atlas A2 (Ascend910B) or A3 (Ascend910_93), got ",
                soc_name != nullptr ? soc_name : "unknown");
    TORCH_CHECK(x.device().type() == c10::DeviceType::PrivateUse1 && context.device() == x.device(),
                "MegaMoE context and x must be on the same NPU");
    TORCH_CHECK(x.dim() == 2 && topk_ids.dim() == 2, "MegaMoE x and topk_ids must be 2D");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16, "MegaMoE arch22 x must be bfloat16");
    TORCH_CHECK(topk_ids.scalar_type() == at::kInt, "MegaMoE topk_ids must be int32");
    TORCH_CHECK(topk_weights.scalar_type() == at::kFloat || topk_weights.scalar_type() == at::kBFloat16,
                "MegaMoE topk_weights must be float32 or bfloat16");
    TORCH_CHECK(ep_world_size > 0 && moe_expert_num >= ep_world_size && moe_expert_num % ep_world_size == 0,
                "MegaMoE invalid moe_expert_num / ep_world_size");
    TORCH_CHECK(!weight1.empty() && weight1.size() == weight2.size(),
                "MegaMoE weight1 and weight2 must be non-empty and have equal length");
    TORCH_CHECK(or_empty(shared_weight1).size() <= kMaxSharedExpertsArch22 &&
                    or_empty(shared_weight2).size() <= kMaxSharedExpertsArch22,
                "MegaMoE arch22 supports at most ", kMaxSharedExpertsArch22, " local shared experts");
    TORCH_CHECK(!(combine_comm_mode == 1 && !or_empty(shared_weight1).empty()),
                "MegaMoE arch22 combine_comm_mode=1 with shared experts is not supported");
    const auto check_on_x_device = [&x](const at::Tensor &tensor, const char *what) {
        TORCH_CHECK(tensor.device() == x.device(), "MegaMoE ", what, " must be on the same NPU as x");
    };
    check_on_x_device(topk_ids, "topk_ids");
    check_on_x_device(topk_weights, "topk_weights");
    const auto check_list_on_x_device = [&check_on_x_device](const std::vector<at::Tensor> &tensors, const char *what) {
        for (const auto &tensor : tensors) {
            check_on_x_device(tensor, what);
        }
    };
    check_list_on_x_device(weight1, "weight1");
    check_list_on_x_device(weight2, "weight2");
    check_list_on_x_device(or_empty(weight_scales1), "weight_scales1");
    check_list_on_x_device(or_empty(weight_scales2), "weight_scales2");
    check_list_on_x_device(or_empty(bias1), "bias1");
    check_list_on_x_device(or_empty(bias2), "bias2");
    check_list_on_x_device(or_empty(shared_weight1), "shared_weight1");
    check_list_on_x_device(or_empty(shared_weight2), "shared_weight2");
    check_list_on_x_device(or_empty(shared_weight_scales1), "shared_weight_scales1");
    check_list_on_x_device(or_empty(shared_weight_scales2), "shared_weight_scales2");
    check_list_on_x_device(or_empty(shared_bias1), "shared_bias1");
    check_list_on_x_device(or_empty(shared_bias2), "shared_bias2");
    if (x_active_mask.has_value() && x_active_mask->defined()) {
        TORCH_CHECK(x_active_mask->scalar_type() == at::kChar, "MegaMoE x_active_mask must be int8");
        check_on_x_device(*x_active_mask, "x_active_mask");
    }
    if (mask_buffer.has_value() && mask_buffer->defined()) {
        TORCH_CHECK(mask_buffer->scalar_type() == at::kInt, "MegaMoE mask_buffer must be int32");
        check_on_x_device(*mask_buffer, "mask_buffer");
    }

    const bool packed_int4 = weight1[0].scalar_type() == at::kInt;
    const int64_t bs = x.size(0);
    const int64_t hidden = x.size(1);
    const c10::DeviceGuard guard(x.device());

    at::Tensor y = at::empty({bs, hidden}, x.options().dtype(x.scalar_type()));
    at::Tensor expert_token_nums = at::empty({moe_expert_num / ep_world_size}, x.options().dtype(at::kInt));

    auto resources = std::make_shared<sgl_mega_moe_arch22::MegaMoeResources>();
    resources->context_d = nd_desc(context, ACL_INT32);
    resources->x_d = nd_desc(x, to_acl_dtype(x.scalar_type()));
    resources->ids_d = nd_desc(topk_ids, ACL_INT32);
    resources->weights_d = nd_desc(topk_weights, to_acl_dtype(topk_weights.scalar_type()));
    resources->w1 = weight_list(weight1, packed_int4);
    resources->w2 = weight_list(weight2, packed_int4);
    resources->s1 = scale_list(or_empty(weight_scales1));
    resources->s2 = scale_list(or_empty(weight_scales2));
    resources->b1 = nd_list(or_empty(bias1), at::kFloat, ACL_FLOAT);
    resources->b2 = nd_list(or_empty(bias2), at::kFloat, ACL_FLOAT);
    resources->mask_d = optional_desc(x_active_mask, ACL_INT8);
    const auto [w1_dtype, w1_format] = weight_dtype_format(weight1[0], packed_int4);
    const auto [w2_dtype, w2_format] = weight_dtype_format(weight2[0], packed_int4);
    const auto &shared_w1 = or_empty(shared_weight1);
    const auto &shared_w2 = or_empty(shared_weight2);
    const bool shared_packed_int4_1 = !shared_w1.empty() && shared_w1[0].scalar_type() == at::kInt;
    const bool shared_packed_int4_2 = !shared_w2.empty() && shared_w2[0].scalar_type() == at::kInt;
    resources->sw1 = weight_list(shared_w1, shared_packed_int4_1, w1_dtype, w1_format);
    resources->sw2 = weight_list(shared_w2, shared_packed_int4_2, w2_dtype, w2_format);
    resources->ss1 = scale_list(or_empty(shared_weight_scales1));
    resources->ss2 = scale_list(or_empty(shared_weight_scales2));
    resources->sb1 = nd_list(or_empty(shared_bias1), at::kFloat, ACL_FLOAT);
    resources->sb2 = nd_list(or_empty(shared_bias2), at::kFloat, ACL_FLOAT);
    resources->rank_mask_d = optional_desc(mask_buffer, ACL_INT32);
    resources->y_d = nd_desc(y, to_acl_dtype(y.scalar_type()));
    resources->counts_d = nd_desc(expert_token_nums, ACL_INT32);

    const auto params = checked_activation_params(
        activation, activation_params.has_value() ? activation_params.value() : std::vector<double>{});
    resources->params_guard = sgl_mega_moe_arch22::make_float_array(params);

    static const auto query = reinterpret_cast<decltype(&aclnnSglMegaMoeGetWorkspaceSize)>(
        sgl_cann::op_api_symbol("aclnnSglMegaMoeGetWorkspaceSize"));
    static const auto execute =
        reinterpret_cast<decltype(&aclnnSglMegaMoe)>(sgl_cann::op_api_symbol("aclnnSglMegaMoe"));

    const int64_t shared_quant_out_dtype =
        shared_expert_quant_out_dtype == kGeDtypeUndefined ? dispatch_quant_out_dtype : shared_expert_quant_out_dtype;
    std::string comm_alg_buf(comm_alg);
    std::string activation_buf(activation);
    const HugeMemGuard huge_mem_guard;
    uint64_t workspace_size = 0;
    aclOpExecutor *executor = nullptr;
    const auto status =
        query(resources->context_d.get(), resources->x_d.get(), resources->ids_d.get(), resources->weights_d.get(),
              resources->w1.get(), resources->w2.get(), resources->s1.get(), resources->s2.get(), resources->b1.get(),
              resources->b2.get(), resources->mask_d.get(), nullptr, resources->sw1.get(), resources->sw2.get(),
              resources->ss1.get(), resources->ss2.get(), resources->sb1.get(), resources->sb2.get(),
              resources->rank_mask_d.get(), moe_expert_num, ep_world_size, ccl_buffer_size, max_recv_token_num,
              dispatch_quant_mode, dispatch_quant_out_dtype, shared_quant_out_dtype, combine_quant_mode,
              comm_alg_buf.data(), num_max_tokens_per_rank, activation_buf.data(), resources->params_guard.get(),
              kGeDtypeUndefined, false, false, 0, topo_type, rank_num_per_server, topk_weights_type, combine_comm_mode,
              resources->y_d.get(), resources->counts_d.get(), &workspace_size, &executor);
    TORCH_CHECK(status == ACL_SUCCESS, "MegaMoE workspace query failed: ", aclGetRecentErrMsg());
    TORCH_CHECK(workspace_size <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
                "MegaMoE workspace exceeds Tensor allocation limit");

    // Reuse one persistent workspace per (device, stream) so async OpCommand queueing
    // across many MoE layers does not hold N separate multi-GB workspaces simultaneously.
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    at::Tensor workspace;
    if (workspace_size > 0) {
        struct StreamWorkspaceKey {
            c10::DeviceIndex device;
            aclrtStream stream;
            bool operator==(const StreamWorkspaceKey &other) const
            {
                return device == other.device && stream == other.stream;
            }
        };
        struct StreamWorkspaceHash {
            size_t operator()(const StreamWorkspaceKey &key) const
            {
                return std::hash<int64_t>{}(static_cast<int64_t>(key.device)) ^ (std::hash<void *>{}(key.stream) << 1);
            }
        };
        static auto *workspace_mutex = new std::mutex();
        static auto *workspace_cache = new std::unordered_map<StreamWorkspaceKey, at::Tensor, StreamWorkspaceHash>();
        const StreamWorkspaceKey key{x.device().index(), stream};
        {
            std::lock_guard<std::mutex> lock(*workspace_mutex);
            auto it = workspace_cache->find(key);
            if (it != workspace_cache->end() && it->second.defined() &&
                static_cast<uint64_t>(it->second.numel()) >= workspace_size) {
                workspace = it->second;
            }
        }
        if (!workspace.defined()) {
            auto candidate = at::empty({static_cast<int64_t>(workspace_size)}, x.options().dtype(at::kByte));
            std::lock_guard<std::mutex> lock(*workspace_mutex);
            auto &cached = (*workspace_cache)[key];
            if (!cached.defined() || static_cast<uint64_t>(cached.numel()) < workspace_size) {
                cached = std::move(candidate);
            }
            workspace = cached;
        }
    }
    auto inputs = std::make_tuple(context, x, topk_ids, topk_weights, weight1, weight2, weight_scales1, weight_scales2,
                                  bias1, bias2, x_active_mask, shared_weight1, shared_weight2, shared_weight_scales1,
                                  shared_weight_scales2, shared_bias1, shared_bias2, mask_buffer);
    auto keep_alive = std::make_shared<decltype(inputs)>(std::move(inputs));
    const auto release_huge_mem = huge_mem_guard.release;
    auto launch = [keep_alive, resources, workspace, workspace_size, executor, stream, release_huge_mem]() -> int {
        const auto result = execute(workspace_size ? workspace.data_ptr() : nullptr, workspace_size, executor, stream);
        if (release_huge_mem != nullptr) {
            release_huge_mem(nullptr, false);
        }
        TORCH_CHECK(result == ACL_SUCCESS, "MegaMoE execution failed: ", aclGetRecentErrMsg());
        return result;
    };
    at_npu::native::OpCommand::RunOpApi("aclnnSglMegaMoe", launch);
    return {y, expert_token_nums};
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(npu, m)
{
    m.def(
        "sgl_mega_moe(Tensor context, Tensor x, Tensor topk_ids, Tensor topk_weights, "
        "Tensor[] weight1, Tensor[] weight2, int moe_expert_num, int ep_world_size, int ccl_buffer_size, "
        "Tensor[]? weight_scales1=None, Tensor[]? weight_scales2=None, Tensor[]? bias1=None, Tensor[]? bias2=None, "
        "Tensor? x_active_mask=None, Tensor[]? shared_weight1=None, Tensor[]? shared_weight2=None, "
        "Tensor[]? shared_weight_scales1=None, Tensor[]? shared_weight_scales2=None, "
        "Tensor[]? shared_bias1=None, Tensor[]? shared_bias2=None, Tensor? mask_buffer=None, "
        "int max_recv_token_num=0, int dispatch_quant_mode=0, int combine_quant_mode=0, str comm_alg='', "
        "int num_max_tokens_per_rank=0, str activation='swiglu', float activation_clamp=-1.0, "
        "float[]? activation_params=None, int topo_type=0, int rank_num_per_server=2, "
        "int topk_weights_type=0, int combine_comm_mode=0, "
        "int dispatch_quant_out_dtype=28, int shared_expert_quant_out_dtype=28) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(npu, PrivateUse1, m)
{
    m.impl("sgl_mega_moe", &sgl_mega_moe);
}
