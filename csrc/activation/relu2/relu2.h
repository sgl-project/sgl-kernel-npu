// BSD 3-Clause License
// Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.

#pragma once

#include <aclnn/acl_meta.h>

#include <memory>

namespace sglang::activation {

using AclTensorPtr = std::shared_ptr<aclTensor>;

struct Relu2Args {
    AclTensorPtr input;
    AclTensorPtr out;
};

// Launch the CANN built-in ops-nn SquaredRelu operator via ACLNN.
void launch_relu2(const Relu2Args &args);

}  // namespace sglang::activation
