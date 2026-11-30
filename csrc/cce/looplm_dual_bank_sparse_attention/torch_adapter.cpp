// Torch adapter for the fused LoopLM dual-bank sparse attention operator,
// exposing torch.ops.cce.looplm_dual_bank_sparse_attention. The kernel
// launches through the host guard archived in libsgl_cce_operators.a.
#ifdef SGL_CPP_CCE_LOOPLM_DUAL_BANK_SPARSE_ATTENTION

#include <ATen/ATen.h>
#include <acl/acl.h>
#include <c10/core/DeviceGuard.h>
#include <cmath>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <tuple>

extern "C" aclError cce_launch_looplm_sfa(void *q, void *qr, void *kv1, void *kr1, void *kv2, void *kr2, void *ids1,
                                          void *ids2, void *block_table, void *q_prefix, void *kv_lens, void *out,
                                          void *max_out, void *sum_out, int heads, int tokens, int batch, int max_pages,
                                          int page_size, float scale, int groups, aclrtStream stream);

namespace {
// Compiled-variant contract (CMake COMPILE_DEFINITIONS): the kernel implements
// exactly this GLM-5.4 surrogate shape set.
constexpr int64_t kHeads = 64;
constexpr int64_t kLatent = 512;
constexpr int64_t kRope = 64;
constexpr int64_t kTopk = 2048;
constexpr int64_t kWindow = 128;

void check_input(const at::Tensor &tensor, c10::Device device, at::ScalarType dtype, const char *name)
{
    TORCH_CHECK(tensor.device() == device, name, " must be on the query NPU");
    TORCH_CHECK(tensor.scalar_type() == dtype, name, " has an unsupported dtype");
    auto format = at_npu::native::get_npu_format(tensor);
    TORCH_CHECK(tensor.is_contiguous() && (format == ACL_FORMAT_ND || format == ACL_FORMAT_NCHW), name,
                " must use contiguous base-format storage");
    TORCH_CHECK(!tensor.requires_grad(), "cce::looplm_dual_bank_sparse_attention is forward-only");
    const auto alignment = dtype == at::kBFloat16 ? 32 : alignof(int32_t);
    TORCH_CHECK(reinterpret_cast<uintptr_t>(tensor.data_ptr()) % alignment == 0, name,
                " has an unaligned base address");
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> looplm_dual_bank_sparse_attention_npu(
    const at::Tensor &query, const at::Tensor &query_rope, const at::Tensor &prefix_kv, const at::Tensor &prefix_kr,
    const at::Tensor &current_kv, const at::Tensor &current_kr, const at::Tensor &topk_indices,
    const at::Tensor &window_indices, const at::Tensor &block_table, const at::Tensor &actual_seq_qlen,
    const at::Tensor &actual_seq_lengths_kv, double scale)
{
    const auto device = query.device();
    TORCH_CHECK(device.type() == c10::DeviceType::PrivateUse1, "expected NPU tensors");
    TORCH_CHECK(query.dim() == 3 && query.size(0) >= 1, "query must be [T,H,D] with T>=1");
    const int64_t tokens = query.size(0), heads = query.size(1);
    TORCH_CHECK(heads == kHeads, "cce backend requires 64 heads");
    TORCH_CHECK(query.size(2) == kLatent, "cce backend requires D=512");
    TORCH_CHECK(query_rope.dim() == 3 && query_rope.size(0) == tokens && query_rope.size(1) == heads &&
                    query_rope.size(2) == kRope,
                "query_rope must be [T,H,64]");
    TORCH_CHECK(std::isfinite(scale) && scale > 0, "scale must be a positive finite number");
    check_input(query, device, at::kBFloat16, "query");
    check_input(query_rope, device, at::kBFloat16, "query_rope");
    for (const auto *pool : {&prefix_kv, &current_kv}) {
        TORCH_CHECK(pool->dim() == 4 && pool->size(2) == 1 && pool->size(3) == kLatent,
                    "kv pools must be [P,Bs,1,512]");
        check_input(*pool, device, at::kBFloat16, "kv pool");
    }
    for (const auto *pool : {&prefix_kr, &current_kr}) {
        TORCH_CHECK(pool->dim() == 4 && pool->size(2) == 1 && pool->size(3) == kRope, "kr pools must be [P,Bs,1,64]");
        check_input(*pool, device, at::kBFloat16, "kr pool");
    }
    const int64_t page_size = prefix_kv.size(1);
    TORCH_CHECK(page_size >= 1 && current_kv.size(1) == page_size, "both banks must share one page size");
    TORCH_CHECK(topk_indices.dim() == 3 && topk_indices.size(0) == tokens && topk_indices.size(1) == 1 &&
                    topk_indices.size(2) == kTopk,
                "topk_indices must be [T,1,2048]");
    check_input(topk_indices, device, at::kInt, "topk_indices");
    TORCH_CHECK(window_indices.dim() == 3 && window_indices.size(0) == tokens && window_indices.size(1) == 1 &&
                    window_indices.size(2) == kWindow,
                "window_indices must be [T,1,128]");
    check_input(window_indices, device, at::kInt, "window_indices");
    TORCH_CHECK(block_table.dim() == 2 && block_table.size(0) >= 1 && block_table.size(1) >= 1,
                "block_table must be [B,max_pages]");
    const int64_t batch = block_table.size(0), max_pages = block_table.size(1);
    check_input(block_table, device, at::kInt, "block_table");
    TORCH_CHECK(actual_seq_qlen.dim() == 1 && actual_seq_qlen.numel() == batch, "actual_seq_qlen must be [B]");
    check_input(actual_seq_qlen, device, at::kInt, "actual_seq_qlen");
    TORCH_CHECK(actual_seq_lengths_kv.dim() == 1 && actual_seq_lengths_kv.numel() == batch,
                "actual_seq_lengths_kv must be [B]");
    check_input(actual_seq_lengths_kv, device, at::kInt, "actual_seq_lengths_kv");
    // Value-level invariants (sum(actual_seq_qlen) == T, per-request
    // kv_len <= max_pages*Bs, page ids inside the pools) are caller
    // guarantees; the kernel clamps every table read defensively.
    const c10::DeviceGuard guard(device);
    int64_t groups = 0;
    TORCH_CHECK(aclrtGetDeviceInfo(device.index(), ACL_DEV_ATTR_CUBE_CORE_NUM, &groups) == ACL_SUCCESS && groups > 0,
                "could not query Cube core count");
    auto output = at::empty_like(query);
    auto maximum = at::empty({1, tokens, heads}, query.options().dtype(at::kFloat));
    auto sum = at::empty({1, tokens, heads}, query.options().dtype(at::kFloat));
    // q_prefix [B+1] int32: zero head + cumsum(actual_seq_qlen), one tiny
    // device-side computation on the current stream.
    auto q_prefix =
        at::cat({at::zeros({1}, actual_seq_qlen.options()), actual_seq_qlen}, 0).cumsum(0).to(at::kInt).contiguous();
    const auto npuStream = c10_npu::getCurrentNPUStream(device.index());
    const auto stream = npuStream.stream();
    TORCH_CHECK(stream != nullptr, "could not acquire the current NPU stream");
    for (const auto *input : {&query, &query_rope, &prefix_kv, &prefix_kr, &current_kv, &current_kr, &topk_indices,
                              &window_indices, &block_table, &actual_seq_qlen, &actual_seq_lengths_kv})
        c10_npu::NPUCachingAllocator::recordStream(input->storage().data_ptr(), npuStream);
    const auto status = cce_launch_looplm_sfa(
        query.data_ptr(), query_rope.data_ptr(), prefix_kv.data_ptr(), prefix_kr.data_ptr(), current_kv.data_ptr(),
        current_kr.data_ptr(), topk_indices.data_ptr(), window_indices.data_ptr(), block_table.data_ptr(),
        q_prefix.data_ptr(), actual_seq_lengths_kv.data_ptr(), output.data_ptr(), maximum.data_ptr(), sum.data_ptr(),
        (int)heads, (int)tokens, (int)batch, (int)max_pages, (int)page_size, (float)scale, (int)groups, stream);
    TORCH_CHECK(status == ACL_SUCCESS, "looplm dual bank sparse attention launch failed: ", status);
    return {output, maximum, sum};
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(cce, m)
{
    m.def(
        "looplm_dual_bank_sparse_attention(Tensor query, Tensor query_rope, Tensor prefix_kv, "
        "Tensor prefix_kr, Tensor current_kv, Tensor current_kr, Tensor topk_indices, "
        "Tensor window_indices, Tensor block_table, Tensor actual_seq_qlen, "
        "Tensor actual_seq_lengths_kv, float scale) -> (Tensor, Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(cce, PrivateUse1, m)
{
    m.impl("looplm_dual_bank_sparse_attention", &looplm_dual_bank_sparse_attention_npu);
}

#endif  // SGL_CPP_CCE_LOOPLM_DUAL_BANK_SPARSE_ATTENTION
