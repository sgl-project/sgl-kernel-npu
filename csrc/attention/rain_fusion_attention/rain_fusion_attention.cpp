// BSD 3-Clause License
// Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.

// HOST bridge for the CANN built-in RainFusionAttention operator. The Torch
// adapter prepares the descriptors; this file resolves the ACLNN entry points
// and queues the launch.

#include "rain_fusion_attention.h"

#include <ATen/ATen.h>
#include <acl/acl.h>
#include <aclnn/acl_meta.h>
#include <aclnn/aclnn_base.h>
#include <aclnnop/aclnn_rain_fusion_attention.h>
#include <torch_npu/csrc/core/npu/DeviceUtils.h>
#include <torch_npu/csrc/core/npu/NPUFunctions.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <torch_npu/csrc/framework/utils/CalcuOpUtil.h>

#include "aclnn_runtime.h"
#include "sgl_log.h"

namespace sglang::attention {
namespace {

constexpr const char *kOpName = "aclnnRainFusionAttention";

using InitHugeMemFn = int (*)(void *, bool);
using UnInitHugeMemFn = void (*)(void *, bool);
using ReleaseHugeMemFn = void (*)(void *, bool);

}  // namespace

void launch_rain_fusion_attention(const RainFusionAttentionArgs &args)
{
    SGL_LOG_DEBUG(
        "op[rain_fusion_attention] launch: head_num=%ld block_size=%ld scale=%g mask_type=%ld inner_precise=%ld "
        "q_layout=%s kv_layout=%s",
        static_cast<long>(args.head_num), static_cast<long>(args.block_size), args.scale,
        static_cast<long>(args.mask_type), static_cast<long>(args.inner_precise),
        args.q_input_layout != nullptr ? args.q_input_layout : "null",
        args.kv_input_layout != nullptr ? args.kv_input_layout : "null");
    static auto queryWorkspace = reinterpret_cast<decltype(&aclnnRainFusionAttentionGetWorkspaceSize)>(
        sgl_cann::op_api_symbol_with_fallback("aclnnRainFusionAttentionGetWorkspaceSize"));
    static auto execute =
        reinterpret_cast<decltype(&aclnnRainFusionAttention)>(sgl_cann::op_api_symbol_with_fallback(kOpName));
    // Best-effort callbacks, skipped when the loaded libraries do not export them.
    static auto initHugeMem = reinterpret_cast<InitHugeMemFn>(sgl_cann::try_op_api_symbol("InitHugeMemThreadLocal"));
    static auto unInitHugeMem =
        reinterpret_cast<UnInitHugeMemFn>(sgl_cann::try_op_api_symbol("UnInitHugeMemThreadLocal"));
    static auto releaseHugeMem = reinterpret_cast<ReleaseHugeMemFn>(sgl_cann::try_op_api_symbol("ReleaseHugeMem"));

    if (initHugeMem != nullptr) {
        initHugeMem(nullptr, false);
    }

    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;
    const auto status = queryWorkspace(args.query.get(), args.key.get(), args.value.get(), args.select_idx.get(),
                                       args.select_num_idx.get(), args.blockshape.get(), args.attn_mask.get(),
                                       args.actual_seq_qlen.get(), args.actual_seq_kvlen.get(), args.block_table.get(),
                                       args.q_input_layout, args.kv_input_layout, args.head_num, args.mask_type,
                                       args.scale, args.inner_precise, args.block_size, args.attention_out.get(),
                                       args.softmax_lse.get(), &workspaceSize, &executor);
    if (status != ACL_SUCCESS) {
        const char *detail = aclGetRecentErrMsg();
        (void)detail;
        SGL_LOG_ERROR("op[rain_fusion_attention] %sGetWorkspaceSize failed: status=%d detail=%s", kOpName,
                      static_cast<int>(status), detail != nullptr ? detail : "none");
    }
    TORCH_CHECK(status == ACL_SUCCESS, "call ", kOpName, "GetWorkspaceSize failed, detail:", aclGetRecentErrMsg());

    // The legacy workspace is allocated for the current NPU device type.
    at::Tensor workspace;
    void *workspaceAddr = nullptr;
    if (workspaceSize != 0) {
        workspace = at::empty({static_cast<int64_t>(workspaceSize)},
                              at::TensorOptions(torch_npu::utils::get_npu_device_type()).dtype(c10::kByte));
        workspaceAddr = const_cast<void *>(workspace.storage().data());
    }

    auto aclStream = c10_npu::getCurrentNPUStream().stream(false);
    auto launch = [args, workspace, workspaceAddr, workspaceSize, executor, aclStream]() -> int {
        // Keep the descriptors and the workspace storage alive through the
        // queued launch.
        (void)args;
        (void)workspace;
        const auto result = execute(workspaceAddr, workspaceSize, executor, aclStream);
        if (result != ACL_SUCCESS) {
            const char *detail = aclGetRecentErrMsg();
            (void)detail;
            SGL_LOG_ERROR("op[rain_fusion_attention] %s failed: status=%d workspace=%llu detail=%s", kOpName,
                          static_cast<int>(result), static_cast<unsigned long long>(workspaceSize),
                          detail != nullptr ? detail : "none");
        }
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

}  // namespace sglang::attention
