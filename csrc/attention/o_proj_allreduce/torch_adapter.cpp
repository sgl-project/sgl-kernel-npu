// SPDX-License-Identifier: Apache-2.0
// Adapted from vllm-ascend (c3d9d04a7), csrc/attention/o_proj_allreduce/op_host/torch_binding.cpp.

#include "aclnn_runtime.h"
#include "aclnn_sgl_oproj_allreduce.h"
#include "op_kernel/o_proj_allreduce_tiling.h"

#include <array>
#include <cstdint>

#include <ATen/ATen.h>
#include <ATen/MemoryOverlap.h>
#include <acl/acl.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>

namespace sgl_kernel_npu::o_proj {
void register_hccl_context(torch::Library &m);
void check_workspace(const at::Tensor &view, int64_t rank, int64_t world, aclrtStream stream);

namespace {
void check_tensor(const at::Tensor &tensor, const char *name, c10::Device device, at::ScalarType dtype,
                  c10::SymInt size)
{
    TORCH_CHECK(tensor.device() == device && tensor.scalar_type() == dtype && tensor.is_contiguous() &&
                    tensor.sym_numel() == size,
                "o_proj_allreduce: expected contiguous ", name, " on ", device, " with ", size, " ", dtype, " values");
}

// This out variant also mutates the HCCL workspace. The Meta path checks the
// same tensor contract without accessing device memory or peer mappings.
void o_proj_meta(const at::Tensor &x, const at::Tensor &packed_weight, const at::Tensor &scale,
                 const at::Tensor &offset, const at::Tensor &deq_scale, const at::Tensor &quant_bias, at::Tensor &out,
                 at::Tensor &workspace, int64_t rank, int64_t world, bool dynamic)
{
    TORCH_CHECK(OProj::IsValidTpGroup(rank, world), "o_proj_allreduce: invalid TP group");
    TORCH_CHECK(x.dim() == 2 && x.is_contiguous() && (x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kChar),
                "o_proj_allreduce: expected contiguous BF16 or INT8 input [M, K]");
    const auto m = x.sym_size(0);
    TORCH_CHECK(m > 0 && m <= c10::SymInt(OProj::kMaxM), "o_proj_allreduce: unsupported M=", m);
    TORCH_CHECK(out.dim() == 2 && out.sym_size(0) == m, "o_proj_allreduce: expected output [M, N]");
    const auto k = x.sym_size(1);
    const auto n = out.sym_size(1);
    const c10::SymInt tile_n(OProj::kTileN);
    TORCH_CHECK(k > 0 && k <= c10::SymInt(OProj::kMaxK) && k % 64 == 0, "o_proj_allreduce: unsupported K=", k);
    TORCH_CHECK(n > 0 && n <= c10::SymInt(OProj::kTileN * OProj::kMaxTiles) && n % tile_n == 0,
                "o_proj_allreduce: unsupported N=", n);
    check_tensor(packed_weight, "packed_weight", x.device(), at::kChar, k * n);
    const bool per_token = dynamic && x.scalar_type() == at::kChar;
    check_tensor(scale, "scale", x.device(), at::kFloat, per_token ? m : c10::SymInt(1));
    check_tensor(offset, "offset", x.device(), at::kFloat, 1);
    check_tensor(deq_scale, "deq_scale", x.device(), at::kFloat, n);
    check_tensor(quant_bias, "quant_bias", x.device(), at::kInt, n);
    check_tensor(out, "out", x.device(), at::kBFloat16, m * n);
    check_tensor(workspace, "workspace", x.device(), at::kByte, o_proj_workspace_size(world));
}

void o_proj_npu(const at::Tensor &x, const at::Tensor &packed_weight, const at::Tensor &scale, const at::Tensor &offset,
                const at::Tensor &deq_scale, const at::Tensor &quant_bias, at::Tensor &out, at::Tensor &workspace,
                int64_t rank, int64_t world, bool dynamic)
{
    o_proj_meta(x, packed_weight, scale, offset, deq_scale, quant_bias, out, workspace, rank, world, dynamic);
    c10_npu::NPUGuard guard(x.device());
    for (const auto *input : {&x, &packed_weight, &scale, &offset, &deq_scale, &quant_bias}) {
        at::assert_no_overlap(*input, out);
        at::assert_no_overlap(*input, workspace);
    }
    at::assert_no_overlap(out, workspace);
    auto stream = c10_npu::getCurrentNPUStream();
    const auto aclStream = stream.stream(false);
    check_workspace(workspace, rank, world, aclStream);
    for (const auto *ptr :
         {x.data_ptr(), packed_weight.data_ptr(), deq_scale.data_ptr(), quant_bias.data_ptr(), out.data_ptr()}) {
        TORCH_CHECK(reinterpret_cast<uintptr_t>(ptr) % 32 == 0, "o_proj_allreduce: unaligned MTE operand");
    }

    static auto query = reinterpret_cast<decltype(&aclnnSglOprojAllreduceGetWorkspaceSize)>(
        sgl_cann::op_api_symbol("aclnnSglOprojAllreduceGetWorkspaceSize"));
    static auto execute =
        reinterpret_cast<decltype(&aclnnSglOprojAllreduce)>(sgl_cann::op_api_symbol("aclnnSglOprojAllreduce"));
    // The in-place HCCL window appears once in the generated ACLNN interface.
    const std::array<at::Tensor, 8> tensors = {x, packed_weight, scale, offset, deq_scale, quant_bias, workspace, out};
    const std::array<aclDataType, 8> types = {x.scalar_type() == at::kChar ? ACL_INT8 : ACL_BF16,
                                              ACL_INT8,
                                              ACL_FLOAT,
                                              ACL_FLOAT,
                                              ACL_FLOAT,
                                              ACL_INT32,
                                              ACL_UINT8,
                                              ACL_BF16};
    std::array<std::shared_ptr<aclTensor>, 8> desc;
    for (size_t i = 0; i < tensors.size(); ++i) {
        desc[i] = sgl_cann::tensor_descriptor(tensors[i], types[i]);
        // The context owns the external HCCL allocation until all ranks drain.
        if (!tensors[i].is_same(workspace)) {
            tensors[i].record_stream(stream);
        }
    }

    uint64_t bytes = 0;
    aclOpExecutor *executor = nullptr;
    auto status = query(desc[0].get(), desc[1].get(), desc[2].get(), desc[3].get(), desc[4].get(), desc[5].get(),
                        desc[6].get(), rank, world, dynamic, desc[7].get(), &bytes, &executor);
    TORCH_CHECK(status == ACL_SUCCESS, "o_proj_allreduce ACLNN workspace query failed: ", aclGetRecentErrMsg());
    TORCH_CHECK(bytes <= INT64_MAX, "o_proj_allreduce ACLNN workspace exceeds the tensor allocation limit");
    at::Tensor scratch;
    if (bytes) {
        scratch = at::empty({static_cast<int64_t>(bytes)}, x.options().dtype(at::kByte));
        scratch.record_stream(stream);
    }

    // Keep the tensors and their descriptors alive through host queue submission.
    auto launch = [tensors, desc, scratch, bytes, executor, aclStream]() -> int {
        auto result = execute(bytes ? scratch.data_ptr() : nullptr, bytes, executor, aclStream);
        TORCH_CHECK(result == ACL_SUCCESS, "o_proj_allreduce ACLNN execution failed: ", aclGetRecentErrMsg());
        return result;
    };
    at_npu::native::OpCommand::RunOpApi("aclnnSglOprojAllreduce", launch);
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(npu, m)
{
    register_hccl_context(m);
    m.def(
        "o_proj_allreduce(Tensor x, Tensor packed_weight, Tensor scale, Tensor offset, Tensor deq_scale, "
        "Tensor quant_bias, Tensor(a!) out, Tensor(b!) workspace, int rank, int world, bool dynamic) -> ()");
}

TORCH_LIBRARY_IMPL(npu, PrivateUse1, m)
{
    m.impl("o_proj_allreduce", TORCH_FN(o_proj_npu));
}

TORCH_LIBRARY_IMPL(npu, Meta, m)
{
    m.impl("o_proj_allreduce", TORCH_FN(o_proj_meta));
}
}  // namespace sgl_kernel_npu::o_proj
