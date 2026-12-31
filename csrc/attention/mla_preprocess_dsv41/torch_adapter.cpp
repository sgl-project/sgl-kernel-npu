#include "aclnn_runtime.h"
#include "aclnn_sgl_mla_preprocess_dsv41.h"
#include "op_kernel/mla_preprocess_dsv41_tiling_data.h"

#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <utility>
#include <limits>
#include <optional>
#include <tuple>
#include <vector>

namespace {
using namespace Dsv41;
using at::Tensor;
using Optional = std::optional<Tensor>;

// Input indices match the generated ACLNN signature. The in-place SWA
// descriptor is shared by the input and reference output, so never rebind it.
constexpr size_t CacheIndex = 8;
constexpr size_t OutputStart = 11;
using Tensors = std::array<Tensor, 14>;

struct Attributes {
    float eps;
    bool returnKv, nz, dynamic, nzFirst;

    bool operator==(const Attributes &rhs) const
    {
        return eps == rhs.eps && returnKv == rhs.returnKv && nz == rhs.nz && dynamic == rhs.dynamic &&
               nzFirst == rhs.nzFirst;
    }
};

struct Argument {
    std::shared_ptr<aclTensor> descriptor;
    void *address = nullptr;
    at::ScalarType dtype = at::ScalarType::Undefined;
    std::vector<int64_t> shape, strides;

    bool matches(const Tensor &t) const
    {
        if (!t.defined()) return !descriptor;
        return descriptor && dtype == t.scalar_type() && t.sizes().equals(shape) && t.strides().equals(strides);
    }
};

struct Plan {
    std::array<Argument, 14> args;
    Attributes attrs;
    aclrtStream stream;
    int device;
    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;
    bool repeatable = false;

    Plan(const Tensors &inputs, Attributes a, aclrtStream s) : attrs(a), stream(s), device(inputs[0].get_device())
    {
        for (size_t i = 0; i < inputs.size(); ++i) {
            const auto &t = inputs[i];
            if (!t.defined()) continue;
            const auto type = t.scalar_type();
            const auto dtype = type == at::kChar    ? ACL_INT8
                               : type == at::kLong  ? ACL_INT64
                               : type == at::kFloat ? ACL_FLOAT
                                                    : ACL_BF16;
            args[i] = {sgl_cann::tensor_descriptor(t, dtype), t.data_ptr(), type, t.sizes().vec(), t.strides().vec()};
        }
        static const auto query = reinterpret_cast<decltype(&aclnnSglMlaPreprocessDsv41GetWorkspaceSize)>(
            sgl_cann::op_api_symbol("aclnnSglMlaPreprocessDsv41GetWorkspaceSize"));
        auto desc = [this](size_t i) { return args[i].descriptor.get(); };
        auto rc = query(desc(0), desc(1), desc(2), desc(3), desc(4), desc(5), desc(6), desc(7), desc(8), desc(9),
                        desc(10), a.eps, a.returnKv, a.nz, a.dynamic, a.nzFirst, desc(11), desc(12), desc(13),
                        &workspaceSize, &executor);
        TORCH_CHECK(rc == ACL_SUCCESS && executor, "MLAPO workspace query failed: ", rc, " ", aclGetRecentErrMsg());
        repeatable = aclSetAclOpExecutorRepeatable(executor) == ACL_SUCCESS;
    }

    Plan(const Plan &) = delete;
    Plan &operator=(const Plan &) = delete;

    ~Plan()
    {
        if (repeatable) aclDestroyAclOpExecutor(executor);
    }

    bool matches(const Tensors &tensors, Attributes a, aclrtStream s, int deviceIndex,
                 const std::array<void *, OutputStart - CacheIndex> &fixed) const
    {
        if (stream != s || device != deviceIndex || !(attrs == a)) return false;
        for (size_t i = CacheIndex; i < OutputStart; ++i) {
            if (args[i].address != fixed[i - CacheIndex]) return false;
        }
        for (size_t i = 0; i < tensors.size(); ++i) {
            if (!args[i].matches(tensors[i])) return false;
        }
        return true;
    }

    bool rebind(const Tensors &tensors)
    {
        for (size_t i = 0; i < tensors.size(); ++i) {
            auto &arg = args[i];
            if (!arg.descriptor) continue;
            void *ptr = tensors[i].data_ptr();
            if (ptr == arg.address) continue;
            // Keep optional inputs at their original addresses. A missing
            // optional input can change the executor's packed input indices.
            if (i >= CacheIndex && i < OutputStart) return false;
            if (!ptr || reinterpret_cast<uintptr_t>(ptr) % 32) return false;
            const auto status = i < OutputStart
                                    ? aclSetInputTensorAddr(executor, i, arg.descriptor.get(), ptr)
                                    : aclSetOutputTensorAddr(executor, i - OutputStart, arg.descriptor.get(), ptr);
            if (status != ACL_SUCCESS) return false;
            arg.address = ptr;
        }
        return true;
    }
};

std::shared_ptr<Plan> prepare(const Tensors &tensors, Attributes attrs, aclrtStream stream)
{
    // One entry per layer in a decode step. The callback retains the plan
    // until ACLNN has submitted the command. Never mutate a queued executor.
    static thread_local std::array<std::shared_ptr<Plan>, 64> plans;
    static thread_local size_t next = 0;
    static thread_local size_t last = plans.size() - 1;
    const int device = tensors[0].get_device();
    std::array<void *, OutputStart - CacheIndex> fixed{};
    for (size_t i = CacheIndex; i < OutputStart; ++i) {
        if (tensors[i].defined()) fixed[i - CacheIndex] = tensors[i].data_ptr();
    }
    // Consecutive layers usually occupy consecutive slots. Check a repeated
    // layer next, then visit the remaining entries exactly once.
    for (size_t i = 0; i < plans.size(); ++i) {
        const size_t index = (last + (i < 2 ? 1 - i : i)) % plans.size();
        auto &entry = plans[index];
        if (!entry || entry.use_count() != 1 || !entry->matches(tensors, attrs, stream, device, fixed)) continue;
        if (entry->rebind(tensors)) {
            last = index;
            return entry;
        }
        entry.reset();
        break;
    }
    auto plan = std::make_shared<Plan>(tensors, attrs, stream);
    if (plan->repeatable) {
        plans[next] = plan;
        last = next;
        next = (next + 1) % plans.size();
    }
    return plan;
}

std::tuple<Tensor, Tensor, Tensor> MlaPreprocessDsv41(const Tensor &x, const Tensor &qa, const Tensor &qb,
                                                      const Optional &kv, const Tensor &qNorm, const Tensor &kvNorm,
                                                      const Tensor &cos, const Tensor &sin, const Tensor &slots,
                                                      Tensor cache, double eps, const Optional &weightScale,
                                                      bool returnKv, bool nz, bool dynamicTiling, bool nzFirst)
{
    const c10::DeviceGuard guard(x.device());
    const bool quant = weightScale.has_value();
    auto check = [&](const Tensor &t, at::ScalarType dtype, bool packed = false) {
        TORCH_CHECK(t.device() == x.device() && t.is_contiguous() && t.scalar_type() == dtype,
                    "mla_preprocess_dsv41 expected a contiguous ", dtype, " tensor on ", x.device());
        const auto format = at_npu::native::get_npu_format(t);
        const bool plain = format == ACL_FORMAT_ND || format == ACL_FORMAT_NCHW || format == ACL_FORMAT_NCDHW;
        TORCH_CHECK(packed ? format == ACL_FORMAT_FRACTAL_NZ : plain, "mla_preprocess_dsv41 expected ",
                    packed ? "NZ" : "plain", " storage, got ", format);
    };
    for (auto *t : {&x, &qNorm, &kvNorm, &cos, &sin}) {
        check(*t, at::kBFloat16);
    }
    check(qa, at::kBFloat16, nzFirst);
    check(cache, at::kBFloat16);
    check(qb, quant ? at::kChar : at::kBFloat16, nz);
    check(slots, at::kLong);
    TORCH_CHECK(x.dim() == 2 && x.size(1) == Hidden && qb.dim() == 2 && qb.size(0) == Rank,
                "Invalid DSV4.1 input or WQB");
    const auto rows = x.size(0);
    const auto width = qb.size(1);
    TORCH_CHECK(
        width > 0 && width <= 64 * Dim && width % Dim == 0 && rows <= UINT32_MAX / std::max<int64_t>(width, Hidden),
        "Invalid DSV4.1 batch or head count");
    TORCH_CHECK(qa.dim() == 2 && qa.size(0) == Hidden && qa.size(1) == (kv ? Rank : Rank + Dim),
                "Expected transposed WQA or joint WQA/WKV");
    if (kv) {
        check(*kv, at::kBFloat16, nzFirst);
        TORCH_CHECK(kv->dim() == 2 && kv->size(0) == Hidden && kv->size(1) == Dim, "Invalid WKV");
    }
    TORCH_CHECK(!nz || quant, "NZ is supported for INT8 WQB only");
    TORCH_CHECK(!nzFirst || kv.has_value(), "NZ first projections require separate WQA and WKV");
    if (quant) {
        auto type = weightScale->scalar_type();
        TORCH_CHECK((type == at::kFloat || type == at::kBFloat16) && weightScale->numel() == width,
                    "Expected one WQB scale per output channel");
        check(*weightScale, type);
    }
    TORCH_CHECK(qNorm.numel() == Rank && kvNorm.numel() == Dim && cos.numel() == rows * Rope &&
                    cos.sizes() == sin.sizes() && slots.numel() == rows && eps > 0,
                "Invalid norm, RoPE or slots");
    TORCH_CHECK(cache.dim() == 4 && cache.size(2) == 1 && cache.size(3) == Dim && cache.numel() > 0 &&
                    cache.numel() / Dim <= UINT32_MAX,
                "Expected BF16 PA_ND SWA cache");

    auto heads = static_cast<uint32_t>(width / Dim);
    auto query = at::empty({rows, heads, Dim}, x.options());
    auto latent = at::empty({rows, Rank}, x.options());
    auto current = at::empty({returnKv ? rows : 0, Dim}, x.options());
    if (rows == 0) {
        return {query, latent, current};
    }

    Tensors tensors{x,
                    qa,
                    qb,
                    qNorm,
                    kvNorm,
                    cos,
                    sin,
                    slots,
                    cache,
                    kv.value_or(Tensor{}),
                    weightScale.value_or(Tensor{}),
                    query,
                    latent,
                    current};
    // A contiguous slice can still have an unaligned storage offset. Both
    // aclCreateTensor and executor rebinding require 32-byte alignment.
    for (size_t i = 0; i < OutputStart; ++i) {
        auto &t = tensors[i];
        if (!t.defined() || reinterpret_cast<uintptr_t>(t.data_ptr()) % 32 == 0) continue;
        TORCH_CHECK(i != CacheIndex, "swa_cache must be 32-byte aligned");
        TORCH_CHECK(at_npu::native::get_npu_format(t) != ACL_FORMAT_FRACTAL_NZ, "NZ weights must be 32-byte aligned");
        t = t.clone(at::MemoryFormat::Contiguous);
    }
    const auto stream = c10_npu::getCurrentNPUStream().stream(false);
    auto plan = prepare(tensors, {static_cast<float>(eps), returnKv, nz, dynamicTiling, nzFirst}, stream);
    TORCH_CHECK(plan->workspaceSize <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
                "ACLNN workspace size exceeds the Tensor allocation limit");
    Tensor workspace;
    if (plan->workspaceSize) {
        workspace = at::empty({static_cast<int64_t>(plan->workspaceSize)}, x.options().dtype(at::kByte));
    }
    static const auto execute =
        reinterpret_cast<decltype(&aclnnSglMlaPreprocessDsv41)>(sgl_cann::op_api_symbol("aclnnSglMlaPreprocessDsv41"));
    auto launch = [plan = std::move(plan), tensors = std::move(tensors), workspace = std::move(workspace)]() -> int {
        (void)tensors;  // Retain storage until this submission has consumed all addresses.
        const auto status = execute(plan->workspaceSize ? workspace.data_ptr() : nullptr, plan->workspaceSize,
                                    plan->executor, plan->stream);
        TORCH_CHECK(status == ACL_SUCCESS, "MLAPO execution failed: ", status, " ", aclGetRecentErrMsg());
        return status;
    };
    at_npu::native::OpCommand::RunOpApiV2("aclnnSglMlaPreprocessDsv41", std::move(launch));
    return {query, latent, current};
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(npu, m)
{
    m.def(
        "mla_preprocess_dsv41(Tensor x, Tensor wqa, Tensor wqb, Tensor? wkv, Tensor q_norm_weight, "
        "Tensor kv_norm_weight, Tensor cos, Tensor sin, Tensor slots, Tensor(a!) swa_cache, "
        "float eps, Tensor? wqb_scale=None, bool return_kv=True, bool nz=False, "
        "bool dynamic_tiling=True, bool nz_first=False"
        ") -> (Tensor, Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(npu, PrivateUse1, m)
{
    m.impl("mla_preprocess_dsv41", &MlaPreprocessDsv41);
}
