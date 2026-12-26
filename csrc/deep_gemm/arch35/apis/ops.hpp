#pragma once

#include "../utils/format.hpp"
#include "gemm.hpp"
#include "attention.hpp"
#include "einsum.hpp"
#include "mega_gate.hpp"

namespace deep_gemm {

inline void register_ops(pybind11::module_ &m)
{
    // GEMM accepts a nullable epilogue. Keep its type local to this extension.
    pybind11::class_<EpilogueClass, std::shared_ptr<EpilogueClass>>(m, "Epilogue", pybind11::module_local());
    gemm_api::register_apis(m);
    attention_api::register_apis(m);
    einsum::register_apis(m);
    mega_gate::register_apis(m);
}

}  // namespace deep_gemm
