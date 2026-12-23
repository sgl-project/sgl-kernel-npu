#include <algorithm>
#include <tuple>
#include <ATen/ATen.h>
#include <torch/library.h>
#include <c10/core/DeviceGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "aclrtlaunch_longcat_lsa_v2_exact.h"
#include "aclrtlaunch_longcat_lsa_restore_windows.h"
#include "aclrtlaunch_longcat_lsa_decode_metadata.h"

namespace {
std::tuple<at::Tensor, at::Tensor> forward(const at::Tensor &query, const at::Tensor &key, const at::Tensor &weights,
                                           const at::Tensor &q_ends, const at::Tensor &lengths, const at::Tensor &pages,
                                           const at::Tensor &metadata, int64_t width, int64_t topk)
{
    const c10::DeviceGuard guard(query.device());
    TORCH_CHECK(query.dim() == 3 && query.size(1) == 32 && query.size(2) == 128 &&
                    query.scalar_type() == at::kBFloat16 && query.is_contiguous(),
                "expected contiguous BF16 query [T, 32, 128]");
    TORCH_CHECK(key.dim() == 4 && key.size(1) == 128 && key.size(2) == 1 && key.size(3) == 128 &&
                    key.scalar_type() == at::kBFloat16 && key.is_contiguous(),
                "expected contiguous BF16 paged key");
    TORCH_CHECK((width == 1 || width == 4) && topk == 1024, "expected width 1 or 4 and TopK 1024");
    TORCH_CHECK(pages.dim() == 2 && pages.size(0) >= 1 && pages.size(0) <= 4 &&
                    pages.size(0) * width == query.size(0) && pages.size(1) > 0 && pages.size(1) <= 8192 &&
                    key.size(0) > 0,
                "invalid paged decode shape");
    TORCH_CHECK(weights.sizes() == query.sizes().slice(0, 2) && weights.scalar_type() == at::kFloat &&
                    weights.is_contiguous() && weights.device() == query.device() && key.device() == query.device(),
                "expected FP32 weights [T, 32] and keys on the query device");
    for (const auto *tensor : {&q_ends, &lengths, &pages, &metadata}) {
        TORCH_CHECK(tensor->device() == query.device() && tensor->is_contiguous() && tensor->scalar_type() == at::kInt,
                    "expected contiguous int32 MLA metadata on the query device");
    }
    TORCH_CHECK(q_ends.numel() == pages.size(0) + 1 && lengths.numel() == pages.size(0) && metadata.numel() == 1024,
                "invalid LongCat metadata lengths");
    constexpr uint32_t cores = 28;
    auto table_width = static_cast<uint32_t>(pages.size(1));
    auto batch = static_cast<uint32_t>(pages.size(0));
    auto max_keys = table_width * 128;
    int64_t bytes = cores * int64_t{4} * (max_keys + 4 * topk) * sizeof(uint32_t);
    auto workspace = at::empty({bytes}, query.options().dtype(at::kByte));
    auto indices = at::empty({query.size(0), 1, topk}, query.options().dtype(at::kInt));
    auto values = at::empty({query.size(0), 1, topk}, query.options().dtype(at::kFloat));
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    const auto launch = [stream, q = query.data_ptr(), k = key.data_ptr(), w = weights.data_ptr(),
                         qe = q_ends.data_ptr(), len = lengths.data_ptr(), table = pages.data_ptr(),
                         plan = metadata.data_ptr(), ids = indices.data_ptr(), scores = values.data_ptr(),
                         scratch = workspace.data_ptr(), batch, width, table_width, max_keys, topk]() -> int {
        return ACLRT_LAUNCH_KERNEL(longcat_lsa_v2_exact)(cores, stream, q, k, w, qe, len, table, plan, ids, scores,
                                                         scratch, batch, static_cast<uint32_t>(width), 128, table_width,
                                                         max_keys, static_cast<uint32_t>(topk));
    };
    at_npu::native::OpCommand::RunOpApi("longcat_lsa_v2_exact", launch);
    return {indices, values};
}

at::Tensor metadata(const at::Tensor &history, int64_t width)
{
    const c10::DeviceGuard guard(history.device());
    TORCH_CHECK(history.dim() == 1 && history.size(0) >= 1 && history.size(0) <= 4 &&
                    history.scalar_type() == at::kInt && history.is_contiguous() && (width == 1 || width == 4),
                "invalid LongCat LSA decode metadata inputs");
    auto output = at::empty({1024}, history.options());
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    const auto launch = [stream, lengths = history.data_ptr(), result = output.data_ptr(),
                         batch = static_cast<uint32_t>(history.size(0)), width]() -> int {
        return ACLRT_LAUNCH_KERNEL(longcat_lsa_decode_metadata)(1, stream, lengths, result, batch,
                                                                static_cast<uint32_t>(width));
    };
    at_npu::native::OpCommand::RunOpApi("longcat_lsa_decode_metadata", launch);
    return output;
}

at::Tensor restore(const at::Tensor &indices, const at::Tensor &scores, const at::Tensor &visible)
{
    const c10::DeviceGuard guard(indices.device());
    TORCH_CHECK(scores.device() == indices.device() && visible.device() == indices.device() && indices.size(0) >= 1 &&
                    indices.size(0) <= 16,
                "invalid decode batch or device");
    TORCH_CHECK(indices.dim() == 3 && indices.size(1) == 1 && indices.size(2) == 1024 &&
                    indices.scalar_type() == at::kInt && indices.is_contiguous() && scores.sizes() == indices.sizes() &&
                    scores.scalar_type() == at::kFloat && scores.is_contiguous() &&
                    visible.numel() == indices.size(0) && visible.scalar_type() == at::kInt && visible.is_contiguous(),
                "invalid LongCat LSA window-restoration inputs");
    const auto rows = static_cast<uint32_t>(indices.size(0));
    auto output = at::empty({rows, 2048}, indices.options());
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    const auto launch = [stream, ids = indices.data_ptr(), score = scores.data_ptr(), end = visible.data_ptr(),
                         result = output.data_ptr(), rows]() -> int {
        return ACLRT_LAUNCH_KERNEL(longcat_lsa_restore_windows)(std::min(rows, uint32_t{64}), stream, ids, score, end,
                                                                result, rows);
    };
    at_npu::native::OpCommand::RunOpApi("longcat_lsa_restore_windows", launch);
    return output;
}
}  // namespace

TORCH_LIBRARY(longcat_lsa_v2_exact, m)
{
    m.def(
        "forward(Tensor q, Tensor k, Tensor weights, Tensor q_ends, "
        "Tensor lengths, Tensor pages, Tensor metadata, int width, int topk) -> (Tensor, Tensor)");
    m.impl("forward", c10::DispatchKey::PrivateUse1, TORCH_FN(forward));
    m.def("metadata(Tensor history_lengths, int width) -> Tensor");
    m.impl("metadata", c10::DispatchKey::PrivateUse1, TORCH_FN(metadata));
    m.def("restore(Tensor indices, Tensor scores, Tensor visible) -> Tensor");
    m.impl("restore", c10::DispatchKey::PrivateUse1, TORCH_FN(restore));
}
