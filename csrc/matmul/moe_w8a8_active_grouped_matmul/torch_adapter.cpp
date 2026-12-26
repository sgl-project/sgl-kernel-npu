// BSD 3-Clause License
// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.

#include "aclnn_runtime.h"
#include "aclnn_sgl_moe_w8a8_active_grouped_matmul.h"
#include "op_kernel/moe_w8a8_active_grouped_matmul_tiling.h"

#include <acl/acl_rt.h>
#include <array>
#include <c10/core/DeviceGuard.h>
#include <cstdint>
#include <limits>
#include <torch/library.h>

namespace {

bool IsSupportedK2Dim(int64_t k2)
{
    return k2 == 128 || k2 == 160 || k2 == 256 || k2 == 320 || k2 == 512 || k2 == 640 || k2 == 768 || k2 == 1024;
}

void CheckNpuTensor(const at::Tensor &tensor, const char *name)
{
    TORCH_CHECK(tensor.device().type() == at::DeviceType::PrivateUse1, name, " must be on an NPU device");
}

void CheckSameDevice(const at::Tensor &tensor, const at::Tensor &reference, const char *name)
{
    TORCH_CHECK(tensor.device() == reference.device(), name, " must be on the same NPU device as x");
}

void CheckWeightTensor(const at::Tensor &weight, int64_t num_experts, int64_t k_dim, int64_t n_dim, const char *name)
{
    CheckNpuTensor(weight, name);
    TORCH_CHECK(weight.scalar_type() == at::kChar, name, " must have dtype int8, got ", weight.scalar_type());
    TORCH_CHECK(weight.is_contiguous(), name, " must be contiguous in logical or packed zN layout");
    const int64_t expectedNumel = num_experts * k_dim * n_dim;
    TORCH_CHECK(weight.numel() == expectedNumel, name, " element count mismatch: expected ", expectedNumel, " for [",
                num_experts, ", ", k_dim, ", ", n_dim, "], got ", weight.numel());
    if (weight.dim() == 3) {
        TORCH_CHECK(weight.size(0) == num_experts && weight.size(1) == k_dim && weight.size(2) == n_dim, name,
                    " 3-D shape must be [", num_experts, ", ", k_dim, ", ", n_dim, "], got ", weight.sizes());
    } else if (weight.dim() == 5) {
        TORCH_CHECK(weight.size(0) == num_experts && weight.size(1) == (n_dim / 32) && weight.size(2) == (k_dim / 16) &&
                        weight.size(3) == 16 && weight.size(4) == 32,
                    name, " 5-D packed zN shape must be [", num_experts, ", ", n_dim / 32, ", ", k_dim / 16,
                    ", 16, 32], got ", weight.sizes());
    } else {
        TORCH_CHECK(false, name, " must be 3-D FRACTAL_NZ [E, K, N] or 5-D packed zN [E, N/32, K/16, 16, 32], got ",
                    weight.dim(), "-D");
    }
}

at::Tensor moe_w8a8_active_grouped_matmul(const at::Tensor &x, const at::Tensor &x_scale, const at::Tensor &w13_weight,
                                          const at::Tensor &w13_scale, const at::Tensor &w2_weight,
                                          const at::Tensor &w2_scale, const at::Tensor &group_list,
                                          int64_t group_list_type, int64_t full_row_min_tiles, int64_t block_dim)
{
    CheckNpuTensor(x, "x");
    for (const auto &item :
         {std::pair{&x_scale, "x_scale"}, std::pair{&w13_weight, "w13_weight"}, std::pair{&w13_scale, "w13_scale"},
          std::pair{&w2_weight, "w2_weight"}, std::pair{&w2_scale, "w2_scale"}, std::pair{&group_list, "group_list"}}) {
        CheckNpuTensor(*item.first, item.second);
        CheckSameDevice(*item.first, x, item.second);
    }

    TORCH_CHECK(x.scalar_type() == at::kChar, "x must be int8, got ", x.scalar_type());
    TORCH_CHECK(x.dim() == 2 && x.is_contiguous(), "x must be a contiguous 2-D tensor");
    TORCH_CHECK(x_scale.scalar_type() == at::kFloat && x_scale.is_contiguous(),
                "x_scale must be a contiguous float32 tensor");
    TORCH_CHECK(x_scale.dim() == 1 || (x_scale.dim() == 2 && x_scale.size(1) == 1),
                "x_scale must have shape [M] or [M, 1], got ", x_scale.sizes());
    TORCH_CHECK(w13_scale.scalar_type() == at::kFloat && w13_scale.dim() == 2 && w13_scale.is_contiguous(),
                "w13_scale must be a contiguous 2-D float32 tensor");
    TORCH_CHECK(w2_scale.scalar_type() == at::kFloat && w2_scale.dim() == 2 && w2_scale.is_contiguous(),
                "w2_scale must be a contiguous 2-D float32 tensor");
    TORCH_CHECK((group_list.scalar_type() == at::kInt || group_list.scalar_type() == at::kLong) &&
                    group_list.dim() == 1 && group_list.is_contiguous(),
                "group_list must be a contiguous 1-D int32 or int64 tensor");
    TORCH_CHECK(group_list_type == 0 || group_list_type == 1, "group_list_type must be 0 (cumsum) or 1 (count), got ",
                group_list_type);
    TORCH_CHECK(full_row_min_tiles >= 0, "full_row_min_tiles must be non-negative, got ", full_row_min_tiles);
    TORCH_CHECK(block_dim >= 0, "block_dim must be non-negative, got ", block_dim);

    const int64_t totalM = x.size(0);
    const int64_t k13 = x.size(1);
    const int64_t numExperts = group_list.size(0);
    const int64_t n13 = w13_scale.size(1);
    const int64_t k2 = n13 / 2;
    const int64_t n2 = w2_scale.size(1);

    TORCH_CHECK(x_scale.numel() == totalM, "x_scale numel (", x_scale.numel(), ") must match x.size(0) (", totalM, ")");
    TORCH_CHECK(numExperts >= 1 && numExperts <= 1024, "num_experts must be in [1, 1024], got ", numExperts);
    TORCH_CHECK(w13_scale.size(0) == numExperts && w2_scale.size(0) == numExperts,
                "w13_scale and w2_scale dim0 must match group_list length (", numExperts, ")");
    TORCH_CHECK((n13 % 2) == 0 && IsSupportedK2Dim(k2),
                "moe_intermediate_size (w13_scale.size(1) / 2) must be one of {128, 160, 256, 320, 512, 640, 768, "
                "1024}, got ",
                k2);
    TORCH_CHECK(k13 >= 64 && k13 <= 7168 && (k13 % 64) == 0,
                "input hidden dimension K must be a multiple of 64 in [64, 7168], got ", k13);
    TORCH_CHECK(n2 >= 512 && n2 <= 7168 && (n2 % 512) == 0,
                "output hidden dimension N2 must be a multiple of 512 in [512, 7168], got ", n2);
    TORCH_CHECK(totalM >= 0 && totalM <= 65535, "total_m must be in [0, 65535], got ", totalM);

    CheckWeightTensor(w13_weight, numExperts, k13, n13, "w13_weight");
    CheckWeightTensor(w2_weight, numExperts, k2, n2, "w2_weight");

    const c10::DeviceGuard deviceGuard(x.device());
    if (totalM == 0) {
        return at::empty({0, n2}, x.options().dtype(at::kBFloat16));
    }

    TORCH_CHECK((numExperts + (totalM + 15) / 16) <= static_cast<int64_t>(optiling::kMoeActiveMaxTiles),
                "num_experts + ceil(total_m / 16) exceeds active tile table capacity (", optiling::kMoeActiveMaxTiles,
                ")");

    const auto deviceId = static_cast<uint32_t>(x.get_device());
    int64_t maxAicCoreNum = 0;
    auto coreStatus = aclrtGetDeviceInfo(deviceId, ACL_DEV_ATTR_CUBE_CORE_NUM, &maxAicCoreNum);
    if (coreStatus != ACL_SUCCESS || maxAicCoreNum <= 0) {
        coreStatus = aclrtGetDeviceInfo(deviceId, ACL_DEV_ATTR_AICORE_CORE_NUM, &maxAicCoreNum);
    }
    TORCH_CHECK(coreStatus == ACL_SUCCESS && maxAicCoreNum > 0, "failed to get the available AIC core count");
    if (block_dim > 0) {
        TORCH_CHECK(block_dim <= maxAicCoreNum, "block_dim must not exceed the available AIC core count ",
                    maxAicCoreNum, ", got ", block_dim);
    }

    at::Tensor xScale1d = (x_scale.dim() == 1) ? x_scale : x_scale.view({totalM});
    at::Tensor tileHeader =
        at::empty({static_cast<int64_t>(optiling::kMoeActiveTotalHdrWords)}, x.options().dtype(at::kInt));
    at::Tensor interX = at::empty({totalM, k2}, x.options().dtype(at::kChar));
    at::Tensor interScale = at::empty({totalM}, x.options().dtype(at::kFloat));
    at::Tensor out = at::zeros({totalM, n2}, x.options().dtype(at::kBFloat16));

    auto stream = c10_npu::getCurrentNPUStream();
    std::array<at::Tensor, 11> tensors = {x,          xScale1d,   w13_weight, w13_scale,  w2_weight, w2_scale,
                                          group_list, tileHeader, interX,     interScale, out};
    for (auto &t : tensors) {
        t.record_stream(stream);
    }

    const aclDataType glAclType = (group_list.scalar_type() == at::kLong) ? ACL_INT64 : ACL_INT32;
    std::array<std::shared_ptr<aclTensor>, 11> descriptors = {
        sgl_cann::tensor_descriptor(x, ACL_INT8),           sgl_cann::tensor_descriptor(xScale1d, ACL_FLOAT),
        sgl_cann::tensor_descriptor(w13_weight, ACL_INT8),  sgl_cann::tensor_descriptor(w13_scale, ACL_FLOAT),
        sgl_cann::tensor_descriptor(w2_weight, ACL_INT8),   sgl_cann::tensor_descriptor(w2_scale, ACL_FLOAT),
        sgl_cann::tensor_descriptor(group_list, glAclType), sgl_cann::tensor_descriptor(tileHeader, ACL_INT32),
        sgl_cann::tensor_descriptor(interX, ACL_INT8),      sgl_cann::tensor_descriptor(interScale, ACL_FLOAT),
        sgl_cann::tensor_descriptor(out, ACL_BF16),
    };

    static auto query = reinterpret_cast<decltype(&aclnnSglMoeW8a8ActiveGroupedMatmulGetWorkspaceSize)>(
        sgl_cann::op_api_symbol("aclnnSglMoeW8a8ActiveGroupedMatmulGetWorkspaceSize"));
    static auto execute = reinterpret_cast<decltype(&aclnnSglMoeW8a8ActiveGroupedMatmul)>(
        sgl_cann::op_api_symbol("aclnnSglMoeW8a8ActiveGroupedMatmul"));

    auto aclStream = stream.stream(false);
    for (int64_t stage = 0; stage < 3; ++stage) {
        uint64_t workspaceSize = 0;
        aclOpExecutor *executor = nullptr;
        const auto status =
            query(descriptors[0].get(), descriptors[1].get(), descriptors[2].get(), descriptors[3].get(),
                  descriptors[4].get(), descriptors[5].get(), descriptors[6].get(), stage, group_list_type,
                  full_row_min_tiles, block_dim, descriptors[7].get(), descriptors[8].get(), descriptors[9].get(),
                  descriptors[10].get(), &workspaceSize, &executor);
        TORCH_CHECK(status == ACL_SUCCESS, "moe_w8a8_active_grouped_matmul stage ", stage,
                    " workspace query failed: ", aclGetRecentErrMsg());
        TORCH_CHECK(workspaceSize <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
                    "ACLNN workspace size exceeds the Tensor allocation limit");

        at::Tensor workspace;
        if (workspaceSize) {
            workspace = at::empty({static_cast<int64_t>(workspaceSize)}, x.options().dtype(at::kByte));
        }
        auto launch = [tensors, descriptors, workspace, workspaceSize, executor, aclStream, stage]() -> int {
            const auto result =
                execute(workspaceSize ? workspace.data_ptr() : nullptr, workspaceSize, executor, aclStream);
            TORCH_CHECK(result == ACL_SUCCESS, "moe_w8a8_active_grouped_matmul stage ", stage,
                        " execution failed: ", aclGetRecentErrMsg());
            return result;
        };
        at_npu::native::OpCommand::RunOpApi("aclnnSglMoeW8a8ActiveGroupedMatmul", launch);
    }

    return out;
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(npu, m)
{
    m.def(
        "moe_w8a8_active_grouped_matmul(Tensor x, Tensor x_scale, Tensor w13_weight, Tensor w13_scale, "
        "Tensor w2_weight, Tensor w2_scale, Tensor group_list, int group_list_type=1, "
        "int full_row_min_tiles=0, int block_dim=0) -> Tensor");
}

TORCH_LIBRARY_IMPL(npu, PrivateUse1, m)
{
    m.impl("moe_w8a8_active_grouped_matmul", &moe_w8a8_active_grouped_matmul);
}
