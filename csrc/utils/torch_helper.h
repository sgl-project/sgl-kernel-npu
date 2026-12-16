// Licensed under the BSD 3-Clause License  (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// The code snippet comes from [CANN].
//
// Copyright (c) [2025] [CANN]. All rights reserved.
//
// This file contains code from [CANN], which is released under
// the CANN Open Software License Agreement Version 2.0 (the "License")
// See the LICENSE file in the root directory of this source tree
// or at https://gitcode.com/cann/ops-nn/blob/master/LICENSE for details.

#ifndef SGL_KERNEL_NPU_TORCH_NPU_HELPER_H
#define SGL_KERNEL_NPU_TORCH_NPU_HELPER_H

#include <ATen/ATen.h>
#include <torch/library.h>

#include <c10/util/StringUtil.h>
#include <exception>
#include <string>

#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"
#include "common_tiling.h"
#include "sgl_log.h"
#include "sgl_tensor_desc.h"

namespace sglang {
namespace npu_kernel {

#define DEVICE_TYPE c10::DeviceType::PrivateUse1

class TorchNpuHelper
{
public:
    inline static at::Tensor CopyTensorHostToDevice(const at::Tensor &cpu_tensor)
    {
        at::Tensor cpuPinMemTensor = cpu_tensor.pin_memory();
        int deviceIndex = 0;
        c10_npu::GetDevice(&deviceIndex);
        return cpuPinMemTensor.to(c10::Device(DEVICE_TYPE, deviceIndex), cpuPinMemTensor.scalar_type(), true, true);
    }

    inline static at::Tensor CopyScalarToDevice(const c10::Scalar &cpu_scalar, at::ScalarType scalar_data_type)
    {
        return CopyTensorHostToDevice(scalar_to_tensor(cpu_scalar).to(scalar_data_type));
    }

    inline static void *ConvertType(const at::Tensor &at_tensor)
    {
        return const_cast<void *>(at_tensor.data_ptr());
    }

    inline static host_utils::DataType ConvertDataType(const at::ScalarType type)
    {
        switch (type) {
            case at::ScalarType::Float:
                return host_utils::DataType::DT_FLOAT;

            case at::ScalarType::Half:
                return host_utils::DataType::DT_FLOAT16;

            case at::ScalarType::BFloat16:
                return host_utils::DataType::DT_BFLOAT16;

            case at::ScalarType::Double:
                return host_utils::DataType::DT_DOUBLE;

            case at::ScalarType::Bool:
                return host_utils::DataType::DT_BOOL;

            case at::ScalarType::Char:
                return host_utils::DataType::DT_INT8;

            case at::ScalarType::Short:
                return host_utils::DataType::DT_INT16;

            case at::ScalarType::Int:
                return host_utils::DataType::DT_INT32;

            case at::ScalarType::Long:
                return host_utils::DataType::DT_INT64;

            case at::ScalarType::Byte:
                return host_utils::DataType::DT_UINT8;

            case at::ScalarType::ComplexFloat:
                return host_utils::DataType::DT_COMPLEX64;

            case at::ScalarType::ComplexDouble:
                return host_utils::DataType::DT_COMPLEX128;
        }

        return host_utils::DataType::DT_MAX;
    }

    template <typename T>
    inline static T ConvertType(T value)
    {
        return value;
    }

    template <typename... Ts>
    inline static constexpr auto ConvertTypes(Ts &...args)
    {
        return std::make_tuple(ConvertType(args)...);
    }
};

// DescribeTensor lives in sgl_tensor_desc.h (included above) so that Torch
// adapters without CANN/tiling dependencies can share it.
}  // namespace npu_kernel
}  // namespace sglang

/**
 * @brief Launch real kernel function on NPU
 *
 * @param kernel_name      [in] name of kernel
 * @param blockdim         [in] dim size of block
 *
 * DEBUG records the launch (kernel name and block dim) when the level is
 * enabled; an exception raised while queuing the launch is logged at ERROR
 * with the kernel name and rethrown unchanged.
 */
#define EXEC_KERNEL_CMD(kernel_name, blockdim, ...)                                                        \
    do {                                                                                                   \
        const long long sgl_log_blockdim = static_cast<long long>(blockdim);                               \
        (void)sgl_log_blockdim;                                                                            \
        SGL_LOG_DEBUG("op[%s] kernel launch: blockdim=%lld", #kernel_name, sgl_log_blockdim);              \
        try {                                                                                              \
            auto acl_stream = c10_npu::getCurrentNPUStream().stream(false);                                \
            auto converted_params = sglang::npu_kernel::TorchNpuHelper::ConvertTypes(__VA_ARGS__);         \
            auto acl_call = [acl_stream, blockdim, converted_params]() -> int {                            \
                std::apply(                                                                                \
                    [&](auto &&...params) {                                                                \
                        ACLRT_LAUNCH_KERNEL(kernel_name)(blockdim, acl_stream, params...);                 \
                    },                                                                                     \
                    converted_params);                                                                     \
                return 0;                                                                                  \
            };                                                                                             \
            at_npu::native::OpCommand::RunOpApi(#kernel_name, acl_call);                                   \
        } catch (const std::exception &sgl_log_exception) {                                                \
            (void)sgl_log_exception;                                                                       \
            SGL_LOG_ERROR("op[%s] kernel launch failed: blockdim=%lld error=%s", #kernel_name,             \
                          sgl_log_blockdim, sgl_log_exception.what());                                     \
            throw;                                                                                         \
        } catch (...) {                                                                                    \
            SGL_LOG_ERROR("op[%s] kernel launch failed: blockdim=%lld error=unknown exception", #kernel_name, \
                          sgl_log_blockdim);                                                               \
            throw;                                                                                         \
        }                                                                                                  \
    } while (false)

#endif  // SGL_KERNEL_NPU_TORCH_NPU_HELPER_H
