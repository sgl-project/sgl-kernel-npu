#include <hccl/hccl.h>  // Load SDK declarations before torch_npu's bundled HCCL header.
#include <pybind11/pybind11.h>
#include <torch/python.h>

#include <deep_jit/python_api.hpp>

#include "apis/mega_mhc.hpp"
#include "apis/mega_moe.hpp"

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include <torch_npu/csrc/core/npu/NPUStream.h>
#pragma GCC diagnostic pop

aclrtStream deep_gemm::get_current_npu_stream()
{
    return c10_npu::getCurrentNPUStream();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.doc() = "DeepGEMM-Ascend MegaMoE and shifted mHC";
    m.def("init", &deep_gemm::init_jit);
    m.def("get_num_sms", [] { return deep_gemm::runtime->get_num_sms(); });
    m.def("set_num_sms", [](int count) { deep_gemm::runtime->set_num_sms(count); });
    m.def("set_dry_run", [](bool enabled) { deep_gemm::runtime->set_dry_run(enabled); });
    deep_gemm::mega_mhc::register_apis(m);
    deep_gemm::mega_moe::register_apis(m);
    deep_jit::register_python_api(m, deep_gemm::jit);
}
