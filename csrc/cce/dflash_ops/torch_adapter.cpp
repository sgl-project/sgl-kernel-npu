#ifdef SGL_CPP_CCE_DFLASH_OPS
#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include "op_kernel/dflash_ops.h"

namespace {

inline int32_t dtype_to_code(at::ScalarType st, const char *name)
{
    if (st == at::kBFloat16) {
        return 0;
    }
    if (st == at::kHalf) {
        return 1;
    }
    if (st == at::kFloat) {
        return 2;
    }
    TORCH_CHECK(false, name, " must be BF16, FP16, or FP32, got ", st);
}

std::tuple<at::Tensor, at::Tensor> vocab_topk(const at::Tensor &scores, int64_t k)
{
    TORCH_CHECK(scores.device().type() == c10::DeviceType::PrivateUse1, "scores must be on NPU");
    TORCH_CHECK(scores.dim() >= 1, "scores must have at least 1 dimension");
    const int64_t vocab_size = scores.size(-1);
    TORCH_CHECK(k >= 1 && k <= 64 && k <= vocab_size, "k must satisfy 1 <= k <= min(64, vocab_size)");

    auto scores_c = scores.is_contiguous() ? scores : scores.contiguous();
    const int64_t num_rows = scores_c.numel() / vocab_size;
    auto out_shape = scores_c.sizes().vec();
    out_shape.back() = k;

    auto out_vals = at::empty(out_shape, scores_c.options());
    auto out_ids = at::empty(out_shape, scores_c.options().dtype(at::kLong));
    if (num_rows == 0) {
        return std::make_tuple(out_vals, out_ids);
    }

    const c10::DeviceGuard guard(scores_c.device());
    auto stream = c10_npu::getCurrentNPUStream(scores_c.get_device());
    const int32_t dtype_code = dtype_to_code(scores_c.scalar_type(), "scores");
    const int32_t num_splits = cce_vocab_topk_num_splits(num_rows, vocab_size, static_cast<int32_t>(k));

    at::Tensor ws_vals;
    at::Tensor ws_ids;
    void *ws_vals_ptr = nullptr;
    void *ws_ids_ptr = nullptr;
    if (num_splits > 1) {
        ws_vals = at::empty({num_rows, num_splits, k}, scores_c.options().dtype(at::kFloat));
        ws_ids = at::empty({num_rows, num_splits, k}, scores_c.options().dtype(at::kLong));
        ws_vals_ptr = ws_vals.data_ptr();
        ws_ids_ptr = ws_ids.data_ptr();
    }

    auto status = cce_launch_vocab_topk(
        scores_c.data_ptr(),
        out_vals.data_ptr(),
        out_ids.data_ptr(),
        ws_vals_ptr,
        ws_ids_ptr,
        num_rows,
        vocab_size,
        static_cast<int32_t>(k),
        num_splits,
        dtype_code,
        stream.stream());
    TORCH_CHECK(status == ACL_SUCCESS, "CCE vocab_topk launch failed: ", status);
    return std::make_tuple(out_vals, out_ids);
}

std::tuple<at::Tensor, at::Tensor> dflash_selector_walk(
    const at::Tensor &scores,
    const at::Tensor &candidate_ids,
    const at::Tensor &uniforms,
    const at::Tensor &temperatures,
    const at::Tensor &greedy_mask)
{
    TORCH_CHECK(scores.device().type() == c10::DeviceType::PrivateUse1, "scores must be on NPU");
    TORCH_CHECK(scores.dim() == 4, "scores must be [batch, slots, top_k, top_k]");
    const int32_t batch_size = static_cast<int32_t>(scores.size(0));
    const int32_t slots = static_cast<int32_t>(scores.size(1));
    const int32_t top_k = static_cast<int32_t>(scores.size(2));
    TORCH_CHECK(scores.size(3) == top_k, "scores last two dims must match top_k");
    TORCH_CHECK(slots >= 1 && slots <= 32, "slots must be in [1, 32]");
    TORCH_CHECK(top_k >= 1 && top_k <= 64, "top_k must be in [1, 64]");

    auto scores_c = scores.is_contiguous() ? scores : scores.contiguous();
    auto cand_c = (candidate_ids.scalar_type() == at::kLong)
        ? (candidate_ids.is_contiguous() ? candidate_ids : candidate_ids.contiguous())
        : candidate_ids.to(at::kLong).contiguous();
    auto unif_c = (uniforms.scalar_type() == at::kFloat)
        ? (uniforms.is_contiguous() ? uniforms : uniforms.contiguous())
        : uniforms.to(at::kFloat).contiguous();
    auto temp_c = (temperatures.scalar_type() == at::kFloat)
        ? (temperatures.is_contiguous() ? temperatures : temperatures.contiguous())
        : temperatures.to(at::kFloat).contiguous();
    auto greedy_c = (greedy_mask.scalar_type() == at::kBool || greedy_mask.scalar_type() == at::kByte)
        ? (greedy_mask.is_contiguous() ? greedy_mask : greedy_mask.contiguous())
        : greedy_mask.to(at::kByte).contiguous();

    auto out_tokens = at::empty({batch_size, slots}, scores_c.options().dtype(at::kLong));
    auto out_q_rows = at::empty({batch_size, slots, top_k}, scores_c.options().dtype(at::kFloat));
    if (batch_size == 0) {
        return std::make_tuple(out_tokens, out_q_rows);
    }

    const c10::DeviceGuard guard(scores_c.device());
    auto stream = c10_npu::getCurrentNPUStream(scores_c.get_device());
    const int32_t dtype_code = dtype_to_code(scores_c.scalar_type(), "scores");

    auto status = cce_launch_dflash_selector_walk(
        scores_c.data_ptr(),
        cand_c.data_ptr(),
        unif_c.data_ptr(),
        temp_c.data_ptr(),
        greedy_c.data_ptr(),
        out_tokens.data_ptr(),
        out_q_rows.data_ptr(),
        batch_size,
        slots,
        top_k,
        dtype_code,
        stream.stream());
    TORCH_CHECK(status == ACL_SUCCESS, "CCE dflash_selector_walk launch failed: ", status);
    return std::make_tuple(out_tokens, out_q_rows);
}

void check_cache_loc_args(
    const at::Tensor &req_pool_indices,
    const at::Tensor &token_pool,
    const at::Tensor &start_offset,
    const at::Tensor &end_offset,
    const at::Tensor &out_cache_loc)
{
    TORCH_CHECK(token_pool.device().type() == c10::DeviceType::PrivateUse1, "token_pool must be on NPU");
    TORCH_CHECK(
        req_pool_indices.scalar_type() == at::kInt || req_pool_indices.scalar_type() == at::kLong,
        "req_pool_indices must be int32 or int64");
    TORCH_CHECK(token_pool.scalar_type() == at::kInt, "token_pool must be int32");
    TORCH_CHECK(start_offset.scalar_type() == at::kLong, "start_offset must be int64");
    TORCH_CHECK(end_offset.scalar_type() == at::kLong, "end_offset must be int64");
    TORCH_CHECK(out_cache_loc.scalar_type() == at::kInt, "out_cache_loc must be int32");
    TORCH_CHECK(token_pool.dim() == 2 && token_pool.is_contiguous(), "token_pool must be 2D contiguous");
    TORCH_CHECK(out_cache_loc.is_contiguous(), "out_cache_loc must be contiguous");
}

at::Tensor cache_loc_update(
    const at::Tensor &req_pool_indices,
    const at::Tensor &token_pool,
    const at::Tensor &start_offset,
    const at::Tensor &end_offset,
    at::Tensor out_cache_loc)
{
    check_cache_loc_args(req_pool_indices, token_pool, start_offset, end_offset, out_cache_loc);
    const int64_t batch_size = req_pool_indices.numel();
    if (batch_size == 0) {
        return out_cache_loc;
    }
    auto req_c = req_pool_indices.is_contiguous() ? req_pool_indices : req_pool_indices.contiguous();
    auto start_c = start_offset.is_contiguous() ? start_offset : start_offset.contiguous();
    auto end_c = end_offset.is_contiguous() ? end_offset : end_offset.contiguous();
    const int64_t row_width = token_pool.size(1);
    const int32_t req_is_i64 = (req_c.scalar_type() == at::kLong) ? 1 : 0;

    const c10::DeviceGuard guard(token_pool.device());
    auto stream = c10_npu::getCurrentNPUStream(token_pool.get_device());
    auto status = cce_launch_cache_loc_update(
        req_c.data_ptr(),
        token_pool.data_ptr(),
        start_c.data_ptr(),
        end_c.data_ptr(),
        out_cache_loc.data_ptr(),
        batch_size,
        row_width,
        req_is_i64,
        stream.stream());
    TORCH_CHECK(status == ACL_SUCCESS, "CCE cache_loc_update launch failed: ", status);
    return out_cache_loc;
}

at::Tensor cache_loc_assign(
    const at::Tensor &req_pool_indices,
    at::Tensor token_pool,
    const at::Tensor &start_offset,
    const at::Tensor &end_offset,
    const at::Tensor &out_cache_loc)
{
    check_cache_loc_args(req_pool_indices, token_pool, start_offset, end_offset, out_cache_loc);
    const int64_t batch_size = req_pool_indices.numel();
    if (batch_size == 0) {
        return token_pool;
    }
    auto req_c = req_pool_indices.is_contiguous() ? req_pool_indices : req_pool_indices.contiguous();
    auto start_c = start_offset.is_contiguous() ? start_offset : start_offset.contiguous();
    auto end_c = end_offset.is_contiguous() ? end_offset : end_offset.contiguous();
    const int64_t row_width = token_pool.size(1);
    const int32_t req_is_i64 = (req_c.scalar_type() == at::kLong) ? 1 : 0;

    const c10::DeviceGuard guard(token_pool.device());
    auto stream = c10_npu::getCurrentNPUStream(token_pool.get_device());
    auto status = cce_launch_cache_loc_assign(
        req_c.data_ptr(),
        token_pool.data_ptr(),
        start_c.data_ptr(),
        end_c.data_ptr(),
        out_cache_loc.data_ptr(),
        batch_size,
        row_width,
        req_is_i64,
        stream.stream());
    TORCH_CHECK(status == ACL_SUCCESS, "CCE cache_loc_assign launch failed: ", status);
    return token_pool;
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(cce, m)
{
    m.def("vocab_topk(Tensor scores, int k) -> (Tensor, Tensor)");
    m.def(
        "dflash_selector_walk(Tensor scores, Tensor candidate_ids, Tensor uniforms, "
        "Tensor temperatures, Tensor greedy_mask) -> (Tensor, Tensor)");
    m.def(
        "cache_loc_update(Tensor req_pool_indices, Tensor token_pool, Tensor start_offset, "
        "Tensor end_offset, Tensor(a!) out_cache_loc) -> Tensor(a!)");
    m.def(
        "cache_loc_assign(Tensor req_pool_indices, Tensor(a!) token_pool, Tensor start_offset, "
        "Tensor end_offset, Tensor out_cache_loc) -> Tensor(a!)");
}

TORCH_LIBRARY_IMPL(cce, PrivateUse1, m)
{
    m.impl("vocab_topk", &vocab_topk);
    m.impl("dflash_selector_walk", &dflash_selector_walk);
    m.impl("cache_loc_update", &cache_loc_update);
    m.impl("cache_loc_assign", &cache_loc_assign);
}
#endif
