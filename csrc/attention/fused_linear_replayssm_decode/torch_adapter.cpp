// Licensed under the BSD 3-Clause License  (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "aclnn_runtime.h"
#include "aclnn_sgl_fused_linear_replayssm_decode.h"
#include <array>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>

namespace sglang::npu_kernel {

void fused_linear_replayssm_decode(const at::Tensor &mixed_qkv, const at::Tensor &a, const at::Tensor &b,
                                   const at::Tensor &A_log, const at::Tensor &dt_bias, double scale,
                                   at::Tensor &initial_state, at::Tensor &d_cache, at::Tensor &k_cache,
                                   at::Tensor &g_cache, at::Tensor &out, const at::Tensor &ssm_state_indices,
                                   const at::Tensor &write_pos, const c10::optional<at::Tensor> &force_flush,
                                   bool use_qk_l2norm_in_kernel, bool is_kda, c10::optional<double> lower_bound)
{
    TORCH_CHECK(mixed_qkv.device().type() == c10::DeviceType::PrivateUse1,
                "fused_linear_replayssm_decode: mixed_qkv must be on an NPU");
    const c10::Device device = mixed_qkv.device();
    const c10::DeviceGuard deviceGuard(device);
    const bool hasForceFlush = force_flush.has_value() && force_flush->defined();

    auto checkDevice = [&](const at::Tensor &t, const char *name) {
        TORCH_CHECK(t.device() == device, "fused_linear_replayssm_decode: ", name, " must be on the same device as "
                    "mixed_qkv");
    };
    checkDevice(a, "a");
    checkDevice(b, "b");
    checkDevice(A_log, "A_log");
    checkDevice(dt_bias, "dt_bias");
    checkDevice(initial_state, "initial_state");
    checkDevice(d_cache, "d_cache");
    checkDevice(k_cache, "k_cache");
    checkDevice(g_cache, "g_cache");
    checkDevice(out, "out");
    checkDevice(ssm_state_indices, "ssm_state_indices");
    checkDevice(write_pos, "write_pos");
    if (hasForceFlush) {
        checkDevice(*force_flush, "force_flush");
    }

    TORCH_CHECK(mixed_qkv.scalar_type() == at::kBFloat16 && a.scalar_type() == at::kBFloat16 &&
                    b.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16,
                "fused_linear_replayssm_decode: mixed_qkv, a, b, and out must be bfloat16");
    TORCH_CHECK(A_log.scalar_type() == at::kFloat && g_cache.scalar_type() == at::kFloat,
                "fused_linear_replayssm_decode: A_log and g_cache must be float32");
    TORCH_CHECK(dt_bias.scalar_type() == at::kFloat || dt_bias.scalar_type() == at::kBFloat16,
                "fused_linear_replayssm_decode: dt_bias must be float32 or bfloat16");
    TORCH_CHECK(initial_state.scalar_type() == at::kFloat || initial_state.scalar_type() == at::kBFloat16,
                "fused_linear_replayssm_decode: initial_state must be float32 or bfloat16");
    TORCH_CHECK(d_cache.scalar_type() == at::kFloat || d_cache.scalar_type() == at::kBFloat16,
                "fused_linear_replayssm_decode: d_cache must be float32 or bfloat16");
    TORCH_CHECK(k_cache.scalar_type() == d_cache.scalar_type(),
                "fused_linear_replayssm_decode: k_cache dtype must match d_cache dtype");
    TORCH_CHECK(!(initial_state.scalar_type() == at::kBFloat16 && d_cache.scalar_type() == at::kFloat),
                "fused_linear_replayssm_decode: bfloat16 initial_state requires bfloat16 d_cache/k_cache");
    TORCH_CHECK(ssm_state_indices.scalar_type() == at::kInt && write_pos.scalar_type() == at::kInt &&
                    (!hasForceFlush || force_flush->scalar_type() == at::kInt),
                "fused_linear_replayssm_decode: ssm_state_indices, write_pos, and force_flush must be int32");
    TORCH_CHECK(!lower_bound.has_value() || is_kda,
                "fused_linear_replayssm_decode: lower_bound is only supported for KDA");

    TORCH_CHECK(mixed_qkv.dim() == 2, "fused_linear_replayssm_decode: mixed_qkv must be 2D");
    TORCH_CHECK(initial_state.dim() == 4, "fused_linear_replayssm_decode: initial_state must be 4D");
    TORCH_CHECK(d_cache.dim() == 4 && k_cache.dim() == 4 && out.dim() == 4,
                "fused_linear_replayssm_decode: d_cache, k_cache, and out must be 4D");
    TORCH_CHECK(g_cache.dim() == (is_kda ? 4 : 3),
                "fused_linear_replayssm_decode: g_cache must be 3D (GDN) or 4D (KDA)");
    TORCH_CHECK(ssm_state_indices.dim() == 1 && write_pos.dim() == 1 && (!hasForceFlush || force_flush->dim() == 1),
                "fused_linear_replayssm_decode: ssm_state_indices, write_pos, and force_flush must be 1D");
    TORCH_CHECK(d_cache.is_contiguous() && k_cache.is_contiguous() && g_cache.is_contiguous() && out.is_contiguous(),
                "fused_linear_replayssm_decode: in-place ring/out tensors must be contiguous");

    const int64_t bs = mixed_qkv.size(0);
    const int64_t numSlots = initial_state.size(0);
    const int64_t hv = initial_state.size(1);
    const int64_t v = initial_state.size(2);
    const int64_t k = initial_state.size(3);
    const int64_t h = k_cache.size(1);
    const int64_t maxCacheLen = d_cache.size(2);

    TORCH_CHECK(initial_state.stride(3) == 1 && initial_state.stride(2) == k && initial_state.stride(1) == v * k &&
                    initial_state.stride(0) >= hv * v * k,
                "fused_linear_replayssm_decode: initial_state inner 3 dims [HV, V, K] must be contiguous");
    TORCH_CHECK(h > 0 && hv > 0 && (hv % h) == 0 && hv <= 256 && (k == 64 || k == 128) && v >= 1 && v <= 128 &&
                    maxCacheLen >= 1 && maxCacheLen <= 32,
                "fused_linear_replayssm_decode: require H>0, HV>0, HV%H==0, HV<=256, K in {64,128}, 1<=V<=128, "
                "1<=L<=32");
    TORCH_CHECK(mixed_qkv.size(1) == 2 * h * k + hv * v,
                "fused_linear_replayssm_decode: mixed_qkv last dim must equal 2*H*K + HV*V");
    TORCH_CHECK(d_cache.sizes() == c10::IntArrayRef({numSlots, hv, maxCacheLen, v}),
                "fused_linear_replayssm_decode: d_cache shape must match [num_slots, HV, L, V]");
    TORCH_CHECK(k_cache.sizes() == c10::IntArrayRef({numSlots, h, maxCacheLen, k}),
                "fused_linear_replayssm_decode: k_cache shape must match [num_slots, H, L, K]");
    if (is_kda) {
        TORCH_CHECK(g_cache.sizes() == c10::IntArrayRef({numSlots, hv, maxCacheLen, k}),
                    "fused_linear_replayssm_decode: KDA g_cache shape must match [num_slots, HV, L, K]");
    } else {
        TORCH_CHECK(g_cache.sizes() == c10::IntArrayRef({numSlots, hv, maxCacheLen}),
                    "fused_linear_replayssm_decode: GDN g_cache shape must match [num_slots, HV, L]");
    }
    TORCH_CHECK(out.sizes() == c10::IntArrayRef({bs, 1, hv, v}),
                "fused_linear_replayssm_decode: out shape must match [B, 1, HV, V]");
    TORCH_CHECK(ssm_state_indices.size(0) == bs && write_pos.size(0) == bs &&
                    (!hasForceFlush || force_flush->size(0) == bs),
                "fused_linear_replayssm_decode: ssm_state_indices, write_pos, and force_flush length must equal B");
    TORCH_CHECK(A_log.numel() == hv, "fused_linear_replayssm_decode: A_log must have HV elements");
    TORCH_CHECK(b.dim() == 2 && b.size(0) == bs && b.size(1) == hv,
                "fused_linear_replayssm_decode: b shape must match [B, HV]");
    if (is_kda) {
        TORCH_CHECK((a.dim() == 3 && a.size(0) == bs && a.size(1) == hv && a.size(2) == k) ||
                        (a.dim() == 2 && a.size(0) == bs && a.size(1) == hv * k),
                    "fused_linear_replayssm_decode: KDA a shape must match [B, HV, K] or [B, HV*K]");
        TORCH_CHECK((dt_bias.dim() == 2 && dt_bias.size(0) == hv && dt_bias.size(1) == k) ||
                        (dt_bias.dim() == 1 && dt_bias.size(0) == hv * k),
                    "fused_linear_replayssm_decode: KDA dt_bias shape must match [HV, K] or [HV*K]");
    } else {
        TORCH_CHECK(a.dim() == 2 && a.size(0) == bs && a.size(1) == hv,
                    "fused_linear_replayssm_decode: GDN a shape must match [B, HV]");
        TORCH_CHECK(dt_bias.dim() == 1 && dt_bias.size(0) == hv,
                    "fused_linear_replayssm_decode: GDN dt_bias shape must match [HV]");
    }

    if (bs == 0) {
        return;
    }

    auto mixQkvC = mixed_qkv.contiguous();
    auto aC = a.contiguous();
    auto bC = b.contiguous();
    auto aLogC = A_log.contiguous();
    auto dtBiasC = dt_bias.contiguous();
    auto indicesC = ssm_state_indices.contiguous();
    auto writePosC = write_pos.contiguous();
    auto forceFlushC = hasForceFlush ? force_flush->contiguous() : at::Tensor{};

    auto stream = c10_npu::getCurrentNPUStream();
    const auto stateType = initial_state.scalar_type() == at::kFloat ? ACL_FLOAT : ACL_BF16;
    const auto ringType = d_cache.scalar_type() == at::kFloat ? ACL_FLOAT : ACL_BF16;
    const auto dtBiasType = dt_bias.scalar_type() == at::kFloat ? ACL_FLOAT : ACL_BF16;

    std::array<at::Tensor, 13> tensors = {mixQkvC, aC,       bC,          aLogC,   dtBiasC,     initial_state, d_cache,
                                          k_cache, g_cache,  indicesC,    writePosC, forceFlushC, out};
    const std::array<aclDataType, 13> types = {ACL_BF16,  ACL_BF16, ACL_BF16,  ACL_FLOAT, dtBiasType,
                                               stateType, ringType, ringType,  ACL_FLOAT, ACL_INT32,
                                               ACL_INT32, ACL_INT32, ACL_BF16};

    std::array<std::shared_ptr<aclTensor>, 13> desc;
    for (size_t i = 0; i < tensors.size(); ++i) {
        if (tensors[i].defined()) {
            desc[i] = sgl_cann::tensor_descriptor(tensors[i], types[i]);
        }
    }

    static auto prepare = reinterpret_cast<decltype(&aclnnSglFusedLinearReplayssmDecodeGetWorkspaceSize)>(
        sgl_cann::op_api_symbol("aclnnSglFusedLinearReplayssmDecodeGetWorkspaceSize"));
    static auto execute = reinterpret_cast<decltype(&aclnnSglFusedLinearReplayssmDecode)>(
        sgl_cann::op_api_symbol("aclnnSglFusedLinearReplayssmDecode"));

    uint64_t bytes = 0;
    aclOpExecutor *executor = nullptr;
    const bool useLowerBound = lower_bound.has_value();
    const double lowerBoundVal = useLowerBound ? *lower_bound : 0.0;
    const int64_t stateSlotStride = initial_state.stride(0);
    auto status = prepare(desc[0].get(), desc[1].get(), desc[2].get(), desc[3].get(), desc[4].get(), desc[5].get(),
                          desc[6].get(), desc[7].get(), desc[8].get(), desc[9].get(), desc[10].get(), desc[11].get(),
                          scale, use_qk_l2norm_in_kernel, is_kda, useLowerBound, lowerBoundVal, stateSlotStride,
                          desc[12].get(), &bytes, &executor);
    TORCH_CHECK(status == ACL_SUCCESS, "fused_linear_replayssm_decode workspace query failed: ", aclGetRecentErrMsg());

    at::Tensor workspace;
    if (bytes > 0) {
        workspace = at::empty({static_cast<int64_t>(bytes)}, mixQkvC.options().dtype(at::kByte));
    }

    auto aclStream = stream.stream(false);
    void *workspacePtr = bytes ? workspace.data_ptr() : nullptr;
    // Workspace reuse follows the allocation stream's submission order.
    auto launch = [tensors, desc, workspacePtr, bytes, executor, aclStream]() -> int {
        auto result = execute(workspacePtr, bytes, executor, aclStream);
        TORCH_CHECK(result == ACL_SUCCESS, "fused_linear_replayssm_decode execution failed: ", aclGetRecentErrMsg());
        return result;
    };
    at_npu::native::OpCommand::RunOpApi("aclnnSglFusedLinearReplayssmDecode", launch);
}

}  // namespace sglang::npu_kernel

TORCH_LIBRARY_FRAGMENT(npu, m)
{
    m.def(
        "fused_linear_replayssm_decode(Tensor mixed_qkv, Tensor a, Tensor b, Tensor A_log, Tensor dt_bias, "
        "float scale, Tensor(a!) initial_state, Tensor(b!) d_cache, Tensor(c!) k_cache, Tensor(d!) g_cache, "
        "Tensor(e!) out, Tensor ssm_state_indices, Tensor write_pos, Tensor? force_flush=None, "
        "bool use_qk_l2norm_in_kernel=False, bool is_kda=False, float? lower_bound=None) -> ()");
}

TORCH_LIBRARY_IMPL(npu, PrivateUse1, m)
{
    m.impl("fused_linear_replayssm_decode", &sglang::npu_kernel::fused_linear_replayssm_decode);
}
