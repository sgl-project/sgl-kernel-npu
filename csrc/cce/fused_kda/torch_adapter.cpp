#ifdef SGL_CPP_CCE_FUSED_KDA
#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <cmath>
#include <optional>

#include "op_kernel/fused_kda.h"

namespace {
using at::Tensor;
using Opt = std::optional<Tensor>;

Tensor fused_kda(const Tensor &qkv, const Tensor &a, const Tensor &beta, const Tensor &z,
                 const Tensor &weight, const Tensor &alog, const Tensor &bias, const Tensor &gamma,
                 const Tensor &history, const Tensor &state, const Tensor &ids, const Opt &accepted,
                 const Opt &snapshots, const Opt &dest, int64_t steps, double scale, double lower,
                 double l2_eps, double rms_eps
#ifdef SGL_KDA_RESIDUAL
                 , const Opt &residual, bool dither
#ifdef SGL_KDA_PACKED_R4
                 , const Opt &narrow
#endif
#endif
                 )
{
    const bool verify = snapshots.has_value();
    TORCH_CHECK(verify == dest.has_value() && verify == accepted.has_value() && (verify || steps == 1),
                "verify requires accepted counts, snapshots and destination indices together");
    TORCH_CHECK(qkv.device().type() == c10::DeviceType::PrivateUse1, "expected NPU tensors");
    TORCH_CHECK(qkv.dim() == 2 && qkv.size(1) % 384 == 0 && qkv.size(1) > 0 &&
                qkv.size(0) > 0 && qkv.numel() <= INT32_MAX && steps >= 1 && steps <= 8 &&
                qkv.size(0) % steps == 0, "expected [B*S,3*H*128] and S in [1,8]");
    const auto tokens = qkv.size(0), channels = qkv.size(1), batch = tokens / steps;
    const auto p = channels / 3, heads = p / 128;
    auto check_input = [&](const Tensor &t) {
        TORCH_CHECK(t.device() == qkv.device(), "all inputs must use the same NPU");
        TORCH_CHECK(!history.is_alias_of(t) && !state.is_alias_of(t) &&
                    (!verify || !snapshots->is_alias_of(t)), "caches must not alias inputs");
    };
    for (const auto *t : {&qkv, &a, &beta, &z, &weight, &alog, &bias, &gamma, &ids}) check_input(*t);
    for (const auto *t : {&qkv, &a, &beta, &z}) {
        TORCH_CHECK(t->dim() == 2 && t->size(0) == tokens && t->stride(1) == 1 &&
                    t->stride(0) >= t->size(1) && t->scalar_type() == at::kBFloat16,
                    "projections must be row-packed BF16");
    }
    TORCH_CHECK(a.size(1) == p && z.size(1) == p && beta.size(1) == heads, "invalid gate dimensions");
    TORCH_CHECK(weight.sizes() == at::IntArrayRef({4, channels}) && weight.is_contiguous() &&
                weight.scalar_type() == at::kBFloat16 && gamma.numel() == 128 && gamma.is_contiguous() &&
                gamma.scalar_type() == at::kBFloat16, "expected BF16 conv [4,3*H*128] and norm [128]");
    TORCH_CHECK(alog.scalar_type() == at::kFloat && alog.is_contiguous() && alog.numel() == heads &&
                bias.scalar_type() == at::kFloat && bias.is_contiguous() && bias.numel() == p,
                "expected FP32 A_log and dt_bias");
    TORCH_CHECK(ids.dim() == 1 && ids.numel() == batch && ids.is_contiguous() &&
                (ids.scalar_type() == at::kInt || ids.scalar_type() == at::kLong), "invalid cache indices");
    TORCH_CHECK(history.device() == qkv.device() && state.device() == qkv.device() &&
                !history.is_alias_of(state), "invalid cache device or alias");
    TORCH_CHECK(history.dim() == 3 && history.size(1) == steps + 2 && history.size(2) == channels &&
                history.stride(2) == 1 && history.stride(1) == channels &&
                history.stride(0) >= (steps + 2) * channels && history.scalar_type() == at::kBFloat16,
                "expected BF16 history [slots,S+2,3*H*128]");
    bool valid_state = state.scalar_type() == at::kBFloat16 || state.scalar_type() == at::kFloat;
#ifdef SGL_KDA_RESIDUAL
    valid_state |= state.scalar_type() == at::kHalf && !verify && !residual;
#endif
    TORCH_CHECK(state.sizes() == at::IntArrayRef({history.size(0), heads, 128, 128}) &&
                valid_state &&
                state.stride(0) >= heads * 16384 && state.stride(1) == 16384 &&
                ((state.stride(2) == 128 && state.stride(3) == 1) ||
                 (state.stride(2) == 1 && state.stride(3) == 128)), "expected VK or KV state pool");
    if (verify) {
        for (const auto *t : {&*accepted, &*dest}) {
            check_input(*t);
            TORCH_CHECK(t->sizes() == ids.sizes() && t->scalar_type() == at::kInt && t->is_contiguous(),
                        "accepted and dest must be contiguous int32 [B]");
        }
        const auto &s = *snapshots;
        TORCH_CHECK(s.device() == qkv.device() && !history.is_alias_of(s) && !state.is_alias_of(s) &&
                    s.scalar_type() == state.scalar_type() && s.dim() == 5 &&
                    s.sizes().slice(1) == at::IntArrayRef({steps, heads, 128, 128}) &&
                    s.stride(0) >= steps * heads * 16384 && s.stride(1) == heads * 16384 &&
                    s.stride(2) == 16384 &&
                    ((s.stride(3) == 128 && s.stride(4) == 1) ||
                     (state.stride(2) == 1 && s.stride(3) == 1 && s.stride(4) == 128)),
                    "expected separate VK snapshots or KV snapshots with KV state in state dtype");
    }
    for (float f : {float(scale), float(l2_eps), float(rms_eps)}) {
        TORCH_CHECK(std::isfinite(f) && f > 0, "scale and eps must be positive");
    }
    TORCH_CHECK(std::isfinite(float(lower)) && lower <= 0, "invalid decay lower bound");
    FusedKdaConfig cfg{int(batch), int(heads), int(steps), state.scalar_type() == at::kBFloat16,
                       state.stride(2) == 1, verify, ids.scalar_type() == at::kLong,
                       verify && snapshots->stride(3) == 1, state.size(0), verify ? snapshots->size(0) : 0, qkv.stride(0), a.stride(0),
                       beta.stride(0), z.stride(0), history.stride(0), state.stride(0),
                       verify ? snapshots->stride(0) : 0, float(scale), float(lower), float(l2_eps), float(rms_eps)};
    void *workspace = verify ? snapshots->data_ptr() : nullptr;
#ifdef SGL_KDA_RESIDUAL
    if (state.scalar_type() == at::kHalf) {
        TORCH_CHECK(cfg.transposed, "half cache requires KV decode");
        cfg.bf16 = 2;
    }
    if (dither) {
        TORCH_CHECK(!verify && cfg.bf16 == 1 && cfg.transposed && !residual, "dither needs BF16 KV decode");
        cfg.bf16 = 3;
    }
    if (residual) {
        const auto &r = *residual;
        TORCH_CHECK(!verify && cfg.bf16 && cfg.transposed, "correction requires BF16 KV decode");
        TORCH_CHECK(r.dim() == 3 && r.size(0) == state.size(0) && r.size(1) == heads &&
                    (r.size(2) == 4096 || r.size(2) == 8192) && r.scalar_type() == at::kByte &&
                    r.is_contiguous() && r.device() == state.device() && !r.is_alias_of(state) &&
                    !r.is_alias_of(history), "invalid correction pool");
        for (const auto *t : {&qkv, &a, &beta, &z, &weight, &alog, &bias, &gamma, &ids})
            TORCH_CHECK(!r.is_alias_of(*t), "correction pool aliases input");
        cfg.scratch_stride = r.size(2);
        workspace = r.data_ptr();
    }
#endif
    void *dest_ptr = verify ? dest->data_ptr() : nullptr;
#ifdef SGL_KDA_PACKED_R4
    // Decode has no verification destination. Reuse that launch argument
    // for read-only per-slot precision metadata without changing the ABI.
    if (narrow) {
        TORCH_CHECK(!verify && residual && cfg.scratch_stride == 8192 &&
                    narrow->scalar_type() == at::kInt && narrow->device() == state.device() &&
                    narrow->dim() == 1 && narrow->size(0) == state.size(0) && narrow->is_contiguous() &&
                    !narrow->is_alias_of(state) && !narrow->is_alias_of(history) &&
                    !narrow->is_alias_of(*residual), "expected int32 [slots] rounding flags for R4 decode");
        dest_ptr = narrow->data_ptr();
    }
#endif
    const c10::DeviceGuard guard(qkv.device());
    auto out = at::empty({tokens, heads, 128}, qkv.options());
    auto err = cce_launch_fused_kda(
        qkv.data_ptr(), a.data_ptr(), beta.data_ptr(), z.data_ptr(), weight.data_ptr(), alog.data_ptr(),
        bias.data_ptr(), gamma.data_ptr(), history.data_ptr(), state.data_ptr(), ids.data_ptr(),
        verify ? accepted->data_ptr() : nullptr, workspace,
        dest_ptr, out.data_ptr(), cfg,
        c10_npu::getCurrentNPUStream(qkv.get_device()).stream());
    TORCH_CHECK(err == ACL_SUCCESS, "CCE fused KDA launch failed: ", err);
    return out;
}

void kda_commit(const Tensor &history, const Tensor &state, const Tensor &scratch,
                const Tensor &dst, const Tensor &src, const Tensor &last)
{
    TORCH_CHECK(state.device().type() == c10::DeviceType::PrivateUse1 &&
                state.dim() == 5 && scratch.dim() == 6 && history.dim() == 4 &&
                (state.scalar_type() == at::kBFloat16 || state.scalar_type() == at::kFloat) &&
                scratch.scalar_type() == state.scalar_type() && history.scalar_type() == at::kBFloat16,
                "expected BF16 history and matching BF16 or FP32 state and snapshots");
    for (const auto *t : {&dst, &src, &last}) {
        TORCH_CHECK(t->device() == state.device() && t->dim() == 1 && t->sizes() == dst.sizes() &&
                    t->scalar_type() == at::kInt && t->is_contiguous() &&
                    !history.is_alias_of(*t) && !state.is_alias_of(*t), "expected int32 [B] metadata");
    }
    TORCH_CHECK(history.device() == state.device() && scratch.device() == state.device() &&
                !history.is_alias_of(state) && !history.is_alias_of(scratch) && !state.is_alias_of(scratch),
                "commit needs independent caches on one NPU");
    const auto layers = state.size(0), slots = state.size(1), heads = state.size(2);
    const auto steps = scratch.size(2), batch = dst.numel();
    TORCH_CHECK(layers > 0 && slots > 0 && heads > 0 && steps >= 1 && steps <= 8 &&
                scratch.size(1) > 0 && heads <= INT32_MAX / 768 && layers <= INT32_MAX / heads &&
                batch <= INT32_MAX / layers / heads, "invalid KDA commit shape");
    TORCH_CHECK(state.size(3) == 128 && state.size(4) == 128 && scratch.size(0) == layers &&
                scratch.sizes().slice(3) == state.sizes().slice(2) &&
                history.sizes() == at::IntArrayRef({layers, slots, steps + 2, heads * 384}),
                "incompatible KDA commit caches");
    auto separated = [](const Tensor &t, int64_t width) {
        return t.stride(1) >= width && (t.size(0) == 1 || t.stride(0) >= t.size(1) * t.stride(1));
    };
    TORCH_CHECK(state.stride(2) == 16384 &&
                ((state.stride(3) == 1 && state.stride(4) == 128) ||
                 (state.stride(3) == 128 && state.stride(4) == 1)) &&
                scratch.strides().slice(3) == state.strides().slice(2) &&
                scratch.stride(2) == heads * 16384 && history.stride(2) == heads * 384 &&
                history.stride(3) == 1 && separated(state, heads * 16384) &&
                separated(scratch, steps * heads * 16384) && separated(history, (steps + 2) * heads * 384),
                "commit expects matching KV or VK layouts and non-overlapping cache rows");
    if (!batch) return;
    KdaCommitConfig cfg{int(layers), int(batch), int(heads), int(steps), int(state.element_size()),
                        slots, scratch.size(1), history.stride(0), history.stride(1), state.stride(0),
                        state.stride(1), scratch.stride(0), scratch.stride(1)};
    const c10::DeviceGuard guard(state.device());
    auto err = cce_launch_kda_commit(history.data_ptr(), state.data_ptr(), scratch.data_ptr(),
        dst.data_ptr(), src.data_ptr(), last.data_ptr(), cfg,
        c10_npu::getCurrentNPUStream(state.get_device()).stream());
    TORCH_CHECK(err == ACL_SUCCESS, "CCE KDA commit failed: ", err);
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(cce, m)
{
    m.def("kda_commit(Tensor(a!) history, Tensor(b!) state, Tensor scratch, "
          "Tensor dst, Tensor src, Tensor last) -> ()");
    m.def("fused_kda(Tensor qkv, Tensor a, Tensor beta, Tensor z, Tensor weight, Tensor alog, "
          "Tensor bias, Tensor gamma, Tensor(a!) history, Tensor(b!) state, Tensor ids, "
          "Tensor? accepted, Tensor(c!)? snapshots, Tensor? dest, int steps, float scale, "
          "float lower, float l2_eps, float rms_eps"
#ifdef SGL_KDA_RESIDUAL
          ", Tensor(d!)? residual=None, bool dither=False"
#ifdef SGL_KDA_PACKED_R4
          ", Tensor? narrow=None"
#endif
#endif
          ") -> Tensor");
}

TORCH_LIBRARY_IMPL(cce, PrivateUse1, m)
{
    m.impl("kda_commit", &kda_commit);
    m.impl("fused_kda", &fused_kda);
}
#endif
