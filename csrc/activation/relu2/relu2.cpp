// BSD 3-Clause License
// Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.

// HOST bridge for the CANN built-in ops-nn SquaredRelu operator.

#include "relu2.h"

#include <ATen/ATen.h>
#include <acl/acl.h>
#include <aclnn/acl_meta.h>
#include <aclnn/aclnn_base.h>
#include <aclnnop/aclnn_squared_relu.h>
#include <torch_npu/csrc/core/npu/DeviceUtils.h>
#include <torch_npu/csrc/core/npu/NPUFunctions.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

#include "aclnn_runtime.h"

namespace sglang::activation {
namespace {

constexpr const char *kOpName = "aclnnSquaredRelu";

using InitHugeMemFn = int (*)(void *, bool);
using UnInitHugeMemFn = void (*)(void *, bool);
using ReleaseHugeMemFn = void (*)(void *, bool);

}  // namespace

void launch_relu2(const Relu2Args &args)
{
    static auto queryWorkspace = reinterpret_cast<decltype(&aclnnSquaredReluGetWorkspaceSize)>(
        sgl_cann::op_api_symbol_with_fallback("aclnnSquaredReluGetWorkspaceSize"));
    static auto execute = reinterpret_cast<decltype(&aclnnSquaredRelu)>(sgl_cann::op_api_symbol_with_fallback(kOpName));
    static auto initHugeMem = reinterpret_cast<InitHugeMemFn>(sgl_cann::try_op_api_symbol("InitHugeMemThreadLocal"));
    static auto unInitHugeMem =
        reinterpret_cast<UnInitHugeMemFn>(sgl_cann::try_op_api_symbol("UnInitHugeMemThreadLocal"));
    static auto releaseHugeMem = reinterpret_cast<ReleaseHugeMemFn>(sgl_cann::try_op_api_symbol("ReleaseHugeMem"));

    if (initHugeMem != nullptr) {
        initHugeMem(nullptr, false);
    }

    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;
    const auto status = queryWorkspace(args.input.get(), args.out.get(), &workspaceSize, &executor);
    TORCH_CHECK(status == ACL_SUCCESS, "call ", kOpName, "GetWorkspaceSize failed, detail:", aclGetRecentErrMsg());

    at::Tensor workspace;
    void *workspaceAddr = nullptr;
    if (workspaceSize != 0) {
        workspace = at::empty({static_cast<int64_t>(workspaceSize)},
                              at::TensorOptions(torch_npu::utils::get_npu_device_type()).dtype(c10::kByte));
        workspaceAddr = const_cast<void *>(workspace.storage().data());
    }

    auto aclStream = c10_npu::getCurrentNPUStream().stream(false);
    auto launch = [args, workspace, workspaceAddr, workspaceSize, executor, aclStream]() -> int {
        // Keep the descriptors and workspace storage alive through the queued launch.
        (void)args;
        (void)workspace;
        const auto result = execute(workspaceAddr, workspaceSize, executor, aclStream);
        TORCH_CHECK(result == ACL_SUCCESS, "call ", kOpName, " failed, detail:", aclGetRecentErrMsg());
        if (releaseHugeMem != nullptr) {
            releaseHugeMem(nullptr, false);
        }
        return result;
    };
    at_npu::native::OpCommand::RunOpApi(kOpName, launch);

    if (unInitHugeMem != nullptr) {
        unInitHugeMem(nullptr, false);
    }
}

}  // namespace sglang::activation
