// BSD 3-Clause License
// Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.

// Torch schema and ACLNN argument conversion for relu2 (ops-nn SquaredRelu).

#include "relu2.h"

#include <ATen/ATen.h>
#include <acl/acl.h>
#include <aclnn/acl_meta.h>
#include <torch/library.h>

#include <vector>

namespace {

aclDataType ToAclDtype(at::ScalarType scalarType)
{
    switch (scalarType) {
        case at::kFloat:
            return ACL_FLOAT;
        case at::kHalf:
            return ACL_FLOAT16;
        case at::kBFloat16:
            return ACL_BF16;
        default:
            TORCH_CHECK(false, "relu2 (ops-nn): unsupported dtype ", c10::toString(scalarType),
                        "; expected float32, float16, or bfloat16");
    }
}

sglang::activation::AclTensorPtr ToAclTensor(const at::Tensor &tensor)
{
    const aclDataType aclType = ToAclDtype(tensor.scalar_type());
    const auto itemSize = tensor.itemsize();
    TORCH_CHECK(itemSize != 0, "relu2 (ops-nn): tensor item size cannot be zero");

    std::vector<int64_t> storageDims{static_cast<int64_t>(tensor.storage().nbytes() / itemSize)};
    auto *descriptor = aclCreateTensor(tensor.sizes().data(), tensor.dim(), aclType, tensor.strides().data(),
                                       tensor.storage_offset(), ACL_FORMAT_ND, storageDims.data(), storageDims.size(),
                                       const_cast<void *>(tensor.storage().data()));
    TORCH_CHECK(descriptor != nullptr, "relu2 (ops-nn): aclCreateTensor failed: ", aclGetRecentErrMsg());
    return {descriptor, [](aclTensor *value) {
                if (value != nullptr) {
                    aclDestroyTensor(value);
                }
            }};
}

at::Tensor relu2(const at::Tensor &x)
{
    TORCH_CHECK(x.defined(), "relu2 (ops-nn): input tensor must be defined");
    TORCH_CHECK(x.is_privateuseone(), "relu2 (ops-nn): input tensor must be on an NPU device");
    (void)ToAclDtype(x.scalar_type());

    // aclnnSquaredRelu requires contiguous output and can fail on strided views;
    // normalize to contiguous storage to match the Triton backend contract.
    const at::Tensor input = x.contiguous();
    at::Tensor output = at::empty_like(input, at::MemoryFormat::Contiguous);
    if (input.numel() == 0) {
        return output;
    }

    const sglang::activation::Relu2Args args{ToAclTensor(input), ToAclTensor(output)};
    sglang::activation::launch_relu2(args);
    return output;
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(npu, m)
{
    m.def("relu2(Tensor x) -> Tensor");
}

TORCH_LIBRARY_IMPL(npu, PrivateUse1, m)
{
    m.impl("relu2", &relu2);
}
