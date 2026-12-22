#ifdef SGL_CPP_CCE_QSA_INDEXER
#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include "op_kernel/qsa_indexer.h"

namespace {

at::Tensor qsa_index_q_norm_rope_store(
    const at::Tensor &qk,
    const at::Tensor &positions,
    const at::Tensor &cos_sin_cache,
    const at::Tensor &axis_map,
    const at::Tensor &weight,
    const at::Tensor &cache_loc,
    at::Tensor &key_state_buffer,
    at::Tensor &rope_position_buffer,
    int64_t num_q_heads,
    int64_t rotary_dim,
    double eps,
    bool is_neox_style,
    int64_t q_heads_padded)
{
    TORCH_CHECK(qk.device().type() == c10::DeviceType::PrivateUse1, "NPU tensors required");
    TORCH_CHECK(qk.scalar_type() == at::kBFloat16 && weight.scalar_type() == at::kBFloat16, "BF16 required");
    TORCH_CHECK(key_state_buffer.scalar_type() == at::kBFloat16, "key_state_buffer must be BF16");
    TORCH_CHECK(rope_position_buffer.scalar_type() == at::kLong, "rope_position_buffer must be int64");
    TORCH_CHECK(cos_sin_cache.scalar_type() == at::kFloat || cos_sin_cache.scalar_type() == at::kBFloat16,
                "cos_sin_cache must be fp32 or bf16");
    const int64_t tokens = qk.size(0);
    const int64_t head_dim = weight.size(0);
    TORCH_CHECK(head_dim == 64 || head_dim == 128 || head_dim == 256, "head_dim must be 64, 128, or 256");
    TORCH_CHECK(rotary_dim > 0 && rotary_dim <= head_dim && (rotary_dim % 2) == 0, "invalid rotary_dim");
    TORCH_CHECK(q_heads_padded >= num_q_heads, "q_heads_padded < num_q_heads");

    auto qk_c = qk.contiguous();
    auto w_c = weight.contiguous();
    auto cs_c = cos_sin_cache.contiguous();
    auto ax_c = axis_map.to(at::kInt).contiguous();
    auto loc_c = cache_loc.contiguous();
    TORCH_CHECK(loc_c.scalar_type() == at::kInt || loc_c.scalar_type() == at::kLong, "cache_loc must be int32/int64");
    TORCH_CHECK(positions.scalar_type() == at::kInt || positions.scalar_type() == at::kLong, "positions must be int32/int64");

    at::Tensor pos_2d = (positions.dim() == 1) ? positions.unsqueeze(0) : positions;
    TORCH_CHECK(pos_2d.dim() == 2 && (pos_2d.size(0) == 1 || pos_2d.size(0) == 3), "positions must be [T] or [3, T]");
    if (pos_2d.stride(1) != 1) {
        pos_2d = pos_2d.contiguous();
    }

    auto q_out = at::empty({tokens, q_heads_padded, head_dim}, qk_c.options());
    if (tokens == 0) {
        return q_out;
    }

    const c10::DeviceGuard guard(qk_c.device());
    auto stream = c10_npu::getCurrentNPUStream(qk_c.get_device());
    auto status = cce_launch_qsa_index_q_norm_rope_store(
        qk_c.data_ptr(),
        q_out.data_ptr(),
        w_c.data_ptr(),
        cs_c.data_ptr(),
        cs_c.scalar_type() == at::kFloat ? 1 : 0,
        ax_c.data_ptr<int32_t>(),
        pos_2d.data_ptr(),
        pos_2d.scalar_type() == at::kLong ? 1 : 0,
        pos_2d.stride(0),
        static_cast<int>(pos_2d.size(0)),
        loc_c.data_ptr(),
        loc_c.scalar_type() == at::kLong ? 1 : 0,
        key_state_buffer.data_ptr(),
        rope_position_buffer.data_ptr<int64_t>(),
        static_cast<int>(tokens),
        static_cast<int>(num_q_heads),
        static_cast<int>(q_heads_padded),
        static_cast<int>(head_dim),
        static_cast<int>(rotary_dim),
        static_cast<float>(eps),
        is_neox_style ? 1 : 0,
        stream.stream());
    TORCH_CHECK(status == ACL_SUCCESS, "CCE qsa_index_q_norm_rope_store launch failed: ", status);
    return q_out;
}

void qsa_index_k_compress_store(
    const at::Tensor &key_state_buffer,
    const at::Tensor &group_locs,
    const at::Tensor &rope_position_buffer,
    const at::Tensor &cos_sin_cache,
    const at::Tensor &axis_map,
    const at::Tensor &weight,
    const at::Tensor &write_locs,
    at::Tensor &compressed_k_buffer,
    int64_t compress_ratio,
    int64_t rotary_dim,
    double eps,
    bool is_neox_style)
{
    TORCH_CHECK(key_state_buffer.device().type() == c10::DeviceType::PrivateUse1, "NPU tensors required");
    TORCH_CHECK(key_state_buffer.scalar_type() == at::kBFloat16 && weight.scalar_type() == at::kBFloat16, "BF16 required");
    TORCH_CHECK(compressed_k_buffer.scalar_type() == at::kBFloat16, "compressed_k_buffer must be BF16");
    TORCH_CHECK(rope_position_buffer.scalar_type() == at::kLong, "rope_position_buffer must be int64");
    TORCH_CHECK(cos_sin_cache.scalar_type() == at::kFloat || cos_sin_cache.scalar_type() == at::kBFloat16,
                "cos_sin_cache must be fp32 or bf16");
    const int64_t num_groups = group_locs.size(0);
    if (num_groups == 0) {
        return;
    }
    const int64_t head_dim = weight.size(0);
    TORCH_CHECK(head_dim == 64 || head_dim == 128 || head_dim == 256, "head_dim must be 64, 128, or 256");
    TORCH_CHECK(compress_ratio > 0 && compress_ratio <= 16, "compress_ratio must be in [1, 16]");
    TORCH_CHECK(rotary_dim > 0 && rotary_dim <= head_dim && (rotary_dim % 2) == 0, "invalid rotary_dim");

    auto ks_c = key_state_buffer.contiguous();
    auto gl_c = group_locs.contiguous();
    auto rp_c = rope_position_buffer.contiguous();
    auto cs_c = cos_sin_cache.contiguous();
    auto ax_c = axis_map.to(at::kInt).contiguous();
    auto w_c = weight.contiguous();
    auto wl_c = write_locs.contiguous();

    const c10::DeviceGuard guard(ks_c.device());
    auto stream = c10_npu::getCurrentNPUStream(ks_c.get_device());
    auto status = cce_launch_qsa_index_k_compress_store(
        ks_c.data_ptr(),
        gl_c.data_ptr(),
        gl_c.scalar_type() == at::kLong ? 1 : 0,
        rp_c.data_ptr<int64_t>(),
        cs_c.data_ptr(),
        cs_c.scalar_type() == at::kFloat ? 1 : 0,
        ax_c.data_ptr<int32_t>(),
        w_c.data_ptr(),
        wl_c.data_ptr(),
        wl_c.scalar_type() == at::kLong ? 1 : 0,
        compressed_k_buffer.data_ptr(),
        static_cast<int>(num_groups),
        static_cast<int>(compress_ratio),
        static_cast<int>(head_dim),
        static_cast<int>(rotary_dim),
        static_cast<float>(eps),
        is_neox_style ? 1 : 0,
        stream.stream());
    TORCH_CHECK(status == ACL_SUCCESS, "CCE qsa_index_k_compress_store launch failed: ", status);
}

at::Tensor qsa_logical_to_physical(
    const at::Tensor &logical_indices,
    const at::Tensor &token_to_batch_idx,
    const at::Tensor &sequence_lengths,
    const at::Tensor &table,
    const c10::optional<at::Tensor> &row_req_pool_indices,
    const c10::optional<at::Tensor> &query_positions,
    int64_t dense_prefix_limit,
    int64_t block_compress_ratio)
{
    TORCH_CHECK(logical_indices.device().type() == c10::DeviceType::PrivateUse1, "NPU tensors required");
    TORCH_CHECK(logical_indices.dim() == 2 && table.dim() == 2, "2-D logical_indices and table required");
    TORCH_CHECK(block_compress_ratio >= 1, "block_compress_ratio must be >= 1");

    const int64_t rows = logical_indices.size(0);
    const int64_t in_cols = logical_indices.size(1);
    const int64_t out_cols = (block_compress_ratio > 1)
        ? (in_cols * block_compress_ratio + block_compress_ratio - 1)
        : in_cols;
    TORCH_CHECK(block_compress_ratio == 1 || in_cols <= 2048, "block_topk <= 2048 required");

    auto out = at::empty({rows, out_cols}, logical_indices.options().dtype(at::kInt));
    if (rows == 0 || out_cols == 0) {
        return out;
    }

    auto idx_c = (logical_indices.stride(1) == 1) ? logical_indices : logical_indices.contiguous();
    auto t2b_c = token_to_batch_idx.contiguous();
    auto seq_c = sequence_lengths.contiguous();
    auto tbl_c = (table.stride(1) == 1) ? table : table.contiguous();

    const bool has_req = row_req_pool_indices.has_value() && row_req_pool_indices->defined();
    at::Tensor req_c = has_req ? row_req_pool_indices->contiguous() : at::Tensor();

    const bool has_qpos = query_positions.has_value() && query_positions->defined();
    at::Tensor qpos_c = has_qpos ? query_positions->contiguous() : at::Tensor();

    const c10::DeviceGuard guard(idx_c.device());
    auto stream = c10_npu::getCurrentNPUStream(idx_c.get_device());
    auto status = cce_launch_qsa_logical_to_physical(
        idx_c.data_ptr(),
        idx_c.scalar_type() == at::kLong ? 1 : 0,
        idx_c.stride(0),
        t2b_c.data_ptr(),
        t2b_c.scalar_type() == at::kLong ? 1 : 0,
        seq_c.data_ptr(),
        seq_c.scalar_type() == at::kLong ? 1 : 0,
        tbl_c.data_ptr(),
        tbl_c.scalar_type() == at::kLong ? 1 : 0,
        tbl_c.stride(0),
        static_cast<int>(tbl_c.size(1)),
        has_req ? req_c.data_ptr() : nullptr,
        has_req && req_c.scalar_type() == at::kLong ? 1 : 0,
        has_qpos ? qpos_c.data_ptr() : nullptr,
        has_qpos && qpos_c.scalar_type() == at::kLong ? 1 : 0,
        out.data_ptr<int32_t>(),
        static_cast<int>(rows),
        static_cast<int>(in_cols),
        static_cast<int>(out_cols),
        static_cast<int>(dense_prefix_limit),
        static_cast<int>(block_compress_ratio),
        stream.stream());
    TORCH_CHECK(status == ACL_SUCCESS, "CCE qsa_logical_to_physical launch failed: ", status);
    return out;
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(cce, m)
{
    m.def(
        "qsa_index_q_norm_rope_store(Tensor qk, Tensor positions, Tensor cos_sin_cache, "
        "Tensor axis_map, Tensor weight, Tensor cache_loc, Tensor(a!) key_state_buffer, "
        "Tensor(b!) rope_position_buffer, int num_q_heads, int rotary_dim, float eps, "
        "bool is_neox_style, int q_heads_padded) -> Tensor");
    m.def(
        "qsa_index_k_compress_store(Tensor key_state_buffer, Tensor group_locs, "
        "Tensor rope_position_buffer, Tensor cos_sin_cache, Tensor axis_map, Tensor weight, "
        "Tensor write_locs, Tensor(a!) compressed_k_buffer, int compress_ratio, int rotary_dim, "
        "float eps, bool is_neox_style) -> ()");
    m.def(
        "qsa_logical_to_physical(Tensor logical_indices, Tensor token_to_batch_idx, "
        "Tensor sequence_lengths, Tensor table, Tensor? row_req_pool_indices=None, "
        "Tensor? query_positions=None, int dense_prefix_limit=0, int block_compress_ratio=1) -> Tensor");
}

TORCH_LIBRARY_IMPL(cce, PrivateUse1, m)
{
    m.impl("qsa_index_q_norm_rope_store", &qsa_index_q_norm_rope_store);
    m.impl("qsa_index_k_compress_store", &qsa_index_k_compress_store);
    m.impl("qsa_logical_to_physical", &qsa_logical_to_physical);
}
#endif
