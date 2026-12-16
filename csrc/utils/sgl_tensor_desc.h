// Licensed under the BSD 3-Clause License  (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Small, dependency-light tensor description helper shared by sgl_log users
// (both direct host operators and Torch/ACLNN adapters). Deliberately avoids
// torch_helper.h's CANN/tiling dependencies so every adapter can include it.
//
// Callers must use DescribeTensor inside a guarded SGL_LOG_* argument so the
// string is only built when the level is enabled.

#ifndef SGL_KERNEL_NPU_SGL_TENSOR_DESC_H
#define SGL_KERNEL_NPU_SGL_TENSOR_DESC_H

#include <ATen/ATen.h>
#include <c10/util/Optional.h>
#include <c10/util/StringUtil.h>

#include <optional>
#include <string>
#include <type_traits>

namespace sglang {
namespace npu_kernel {

inline std::string DescribeTensor(const at::Tensor &tensor)
{
    if (!tensor.defined()) {
        return "undefined";
    }
    return c10::str("shape=", tensor.sizes(), " dtype=", tensor.scalar_type(), " device=", tensor.device(),
                    " contiguous=", tensor.is_contiguous() ? "true" : "false");
}

template <typename OptionalTensor,
          typename = std::enable_if_t<std::is_same_v<OptionalTensor, std::optional<at::Tensor>> ||
                                      std::is_same_v<OptionalTensor, c10::optional<at::Tensor>>>>
inline std::string DescribeTensor(const OptionalTensor &tensor)
{
    return tensor.has_value() ? DescribeTensor(*tensor) : std::string("none");
}

inline std::string DescribeTensor(const at::TensorList &tensors)
{
    if (tensors.empty()) {
        return "list[]";
    }
    return c10::str("list[", tensors.size(), "] first={", DescribeTensor(tensors[0]), "}");
}

}  // namespace npu_kernel
}  // namespace sglang

#endif  // SGL_KERNEL_NPU_SGL_TENSOR_DESC_H
