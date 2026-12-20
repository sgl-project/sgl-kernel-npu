// SPDX-License-Identifier: MIT
// Adapted from DeepSeek DeepGEMM-Ascend. See LICENSE.
#include <hccl/hccl.h>  // Load SDK declarations before torch_npu's bundled HCCL header.
#include <pybind11/pybind11.h>
#include <torch/python.h>

#include <deep_jit/python_api.hpp>

#include "jit/jit.hpp"
#ifdef DG_BUILD_OPS
#include "apis/ops.hpp"
#endif
#ifdef DG_BUILD_EP8
#include "apis/mega_moe.hpp"
#endif

#include <torch_npu/csrc/core/npu/NPUStream.h>

aclrtStream deep_gemm::get_current_npu_stream()
{
    return c10_npu::getCurrentNPUStream();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("init", &deep_gemm::init_jit);
    m.def("get_num_sms", [] { return deep_gemm::runtime->get_num_sms(); });
    m.def("set_num_sms", [](int count) { deep_gemm::runtime->set_num_sms(count); });
    m.def("set_dry_run", [](bool enabled) { deep_gemm::runtime->set_dry_run(enabled); });
#ifdef DG_BUILD_OPS
    auto ops = m.def_submodule("ops");
    deep_gemm::register_ops(ops);
#endif
#ifdef DG_BUILD_EP8
    deep_gemm::mega_moe::register_apis(m);
#endif
    deep_jit::register_python_api(m, deep_gemm::jit);
}
