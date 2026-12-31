// Copyright (c) 2026 Huawei Technologies Co., Ltd
// All rights reserved.
//
// SPDX-License-Identifier: MIT

#ifndef SGL_KERNEL_NPU_HYPER_CONN_LIMITS_H
#define SGL_KERNEL_NPU_HYPER_CONN_LIMITS_H

#ifndef __CCE_AICORE__
#include <cstdint>
#endif

namespace sglang {
namespace npu_kernel {
namespace hyper_conn {

// Maximum hyper-connection branch count shared by host validation and the
// per-row gate buffer in the combine kernel.
constexpr uint32_t MAX_BRANCHES = 8;

}  // namespace hyper_conn
}  // namespace npu_kernel
}  // namespace sglang

#endif  // SGL_KERNEL_NPU_HYPER_CONN_LIMITS_H
