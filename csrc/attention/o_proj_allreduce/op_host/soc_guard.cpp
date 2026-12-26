// SPDX-License-Identifier: Apache-2.0
// Adapted from vllm-ascend (c3d9d04a7), csrc/kernels/compat/soc_guard.cpp.

#include <atomic>

#include "acl/acl_rt.h"

namespace {
// The main library can load before the worker selects an NPU.
std::atomic<bool> soc_query_failed{false};
}  // namespace

// Only this kernel's generated registration code is redirected here.
extern "C" const char *sgl_o_proj_checked_soc_name()
{
    const char *soc_name = aclrtGetSocName();
    if (soc_name == nullptr) {
        soc_query_failed.store(true, std::memory_order_relaxed);
        // CANN's generated registration code constructs a std::string from
        // this result. An empty name safely fails its SoC compatibility check.
        return "";
    }
    return soc_name;
}

extern "C" bool sgl_o_proj_soc_query_failed() noexcept
{
    return soc_query_failed.load(std::memory_order_relaxed);
}
