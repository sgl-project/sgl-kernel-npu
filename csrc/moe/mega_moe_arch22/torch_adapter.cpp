// SPDX-License-Identifier: Apache-2.0
#include "aclnn_runtime.h"
#include "aclnn_sgl_mega_moe.h"

#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include <torch_npu/csrc/aten/NPUNativeFunctions.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <tuple>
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

std::shared_ptr<aclTensor> tensor_desc(const at::Tensor &tensor, aclDataType dtype, aclFormat format,
                                       const std::vector<int64_t> &storage_sizes)
{
    auto *desc =
        aclCreateTensor(tensor.sizes().data(), tensor.dim(), dtype, tensor.strides().data(), tensor.storage_offset(),
                        format, storage_sizes.data(), storage_sizes.size(), tensor.data_ptr());
    TORCH_CHECK(desc != nullptr, "MegaMoE aclCreateTensor failed: ", aclGetRecentErrMsg());
    return {desc, [](aclTensor *value) { aclDestroyTensor(value); }};
}

std::shared_ptr<aclTensor> nd_desc(const at::Tensor &tensor, aclDataType dtype)
{
    return tensor_desc(tensor, dtype, ACL_FORMAT_ND, tensor.sizes().vec());
}

std::shared_ptr<aclTensor> weight_desc(const at::Tensor &tensor, bool packed_int4)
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
                                     ACL_FORMAT_FRACTAL_NZ, shape.data(), shape.size(), tensor.data_ptr());
        TORCH_CHECK(desc != nullptr, "MegaMoE packed INT4 descriptor failed: ", aclGetRecentErrMsg());
        return {desc, [](aclTensor *value) { aclDestroyTensor(value); }};
    }
    const auto format = static_cast<aclFormat>(at_npu::native::get_npu_format(tensor));
    return tensor_desc(tensor, to_acl_dtype(tensor.scalar_type()), format,
                       at_npu::native::get_npu_storage_sizes(tensor));
}

class TensorListHolder
{
public:
    TensorListHolder() = default;

    TensorListHolder(const std::vector<at::Tensor> &tensors, bool packed_int4)
    {
        init(tensors, [&](const at::Tensor &tensor) { return weight_desc(tensor, packed_int4); });
    }

    TensorListHolder(const std::vector<at::Tensor> &tensors, aclDataType dtype)
    {
        init(tensors, [dtype](const at::Tensor &tensor) {
            TORCH_CHECK(tensor.defined() && tensor.device().type() == c10::DeviceType::PrivateUse1,
                        "MegaMoE tensor list entries must be NPU tensors");
            return nd_desc(tensor, dtype);
        });
    }

    ~TensorListHolder()
    {
        if (list_ != nullptr) {
            aclDestroyTensorList(list_);
        }
    }

    TensorListHolder(const TensorListHolder &) = delete;
    TensorListHolder &operator=(const TensorListHolder &) = delete;

    const aclTensorList *get() const
    {
        return list_;
    }

private:
    template <typename MakeDesc>
    void init(const std::vector<at::Tensor> &tensors, MakeDesc make_desc)
    {
        if (tensors.empty()) {
            list_ = aclCreateTensorList(nullptr, 0);
            TORCH_CHECK(list_ != nullptr, "MegaMoE aclCreateTensorList(empty) failed: ", aclGetRecentErrMsg());
            return;
        }
        descs_.reserve(tensors.size());
        raw_.reserve(tensors.size());
        for (const auto &tensor : tensors) {
            descs_.emplace_back(make_desc(tensor));
            raw_.push_back(descs_.back().get());
        }
        list_ = aclCreateTensorList(raw_.data(), raw_.size());
        TORCH_CHECK(list_ != nullptr, "MegaMoE aclCreateTensorList failed: ", aclGetRecentErrMsg());
    }

    std::vector<std::shared_ptr<aclTensor>> descs_;
    std::vector<const aclTensor *> raw_;
    aclTensorList *list_ = nullptr;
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
    int64_t topk_weights_type, int64_t combine_comm_mode)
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
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kHalf,
                "MegaMoE arch22 x must be bfloat16 or float16");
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

    const bool packed_int4 = weight1[0].scalar_type() == at::kInt;
    const int64_t bs = x.size(0);
    const int64_t hidden = x.size(1);
    const c10::DeviceGuard guard(x.device());

    at::Tensor y = at::empty({bs, hidden}, x.options().dtype(x.scalar_type()));
    at::Tensor expert_token_nums = at::empty({moe_expert_num / ep_world_size}, x.options().dtype(at::kInt));

    auto context_d = nd_desc(context, ACL_INT32);
    auto x_d = nd_desc(x, to_acl_dtype(x.scalar_type()));
    auto ids_d = nd_desc(topk_ids, ACL_INT32);
    auto weights_d = nd_desc(topk_weights, to_acl_dtype(topk_weights.scalar_type()));
    TensorListHolder w1(weight1, packed_int4);
    TensorListHolder w2(weight2, packed_int4);
    TensorListHolder s1(or_empty(weight_scales1), ACL_UINT64);
    TensorListHolder s2(or_empty(weight_scales2), ACL_UINT64);
    TensorListHolder b1(or_empty(bias1), ACL_FLOAT);
    TensorListHolder b2(or_empty(bias2), ACL_FLOAT);
    auto mask_d = optional_desc(x_active_mask, ACL_INT8);
    TensorListHolder sw1(or_empty(shared_weight1), packed_int4);
    TensorListHolder sw2(or_empty(shared_weight2), packed_int4);
    TensorListHolder ss1(or_empty(shared_weight_scales1), ACL_UINT64);
    TensorListHolder ss2(or_empty(shared_weight_scales2), ACL_UINT64);
    TensorListHolder sb1(or_empty(shared_bias1), ACL_FLOAT);
    TensorListHolder sb2(or_empty(shared_bias2), ACL_FLOAT);
    auto rank_mask_d = optional_desc(mask_buffer, ACL_INT32);
    auto y_d = nd_desc(y, to_acl_dtype(y.scalar_type()));
    auto counts_d = nd_desc(expert_token_nums, ACL_INT32);

    const auto params = checked_activation_params(
        activation, activation_params.has_value() ? activation_params.value() : std::vector<double>{});
    auto *float_array = aclCreateFloatArray(params.data(), params.size());
    TORCH_CHECK(float_array != nullptr, "MegaMoE aclCreateFloatArray failed: ", aclGetRecentErrMsg());
    const auto params_guard =
        std::shared_ptr<aclFloatArray>(float_array, [](aclFloatArray *value) { aclDestroyFloatArray(value); });

    static const auto query = reinterpret_cast<decltype(&aclnnSglMegaMoeGetWorkspaceSize)>(
        sgl_cann::op_api_symbol("aclnnSglMegaMoeGetWorkspaceSize"));
    static const auto execute =
        reinterpret_cast<decltype(&aclnnSglMegaMoe)>(sgl_cann::op_api_symbol("aclnnSglMegaMoe"));

    uint64_t workspace_size = 0;
    aclOpExecutor *executor = nullptr;
    const auto status =
        query(context_d.get(), x_d.get(), ids_d.get(), weights_d.get(), w1.get(), w2.get(), s1.get(), s2.get(),
              b1.get(), b2.get(), mask_d.get(), nullptr, sw1.get(), sw2.get(), ss1.get(), ss2.get(), sb1.get(),
              sb2.get(), rank_mask_d.get(), moe_expert_num, ep_world_size, ccl_buffer_size, max_recv_token_num,
              dispatch_quant_mode, kGeDtypeUndefined, kGeDtypeUndefined, combine_quant_mode,
              const_cast<char *>(comm_alg.c_str()), num_max_tokens_per_rank, const_cast<char *>(activation.c_str()),
              params_guard.get(), kGeDtypeUndefined, false, false, 0, topo_type, rank_num_per_server, topk_weights_type,
              combine_comm_mode, y_d.get(), counts_d.get(), &workspace_size, &executor);
    TORCH_CHECK(status == ACL_SUCCESS, "MegaMoE workspace query failed: ", aclGetRecentErrMsg());
    TORCH_CHECK(workspace_size <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
                "MegaMoE workspace exceeds Tensor allocation limit");

    auto workspace = at::empty({static_cast<int64_t>(workspace_size)}, x.options().dtype(at::kByte));
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    auto launch = [workspace, workspace_size, executor, stream]() -> int {
        const auto result = execute(workspace_size ? workspace.data_ptr() : nullptr, workspace_size, executor, stream);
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
        "int topk_weights_type=0, int combine_comm_mode=0) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(npu, PrivateUse1, m)
{
    m.impl("sgl_mega_moe", &sgl_mega_moe);
}
