// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdlib>
#include <dlfcn.h>
#include <string>

#include <acl/acl.h>
#include <hccl/hccl_comm.h>

namespace sgl_kernel_npu::o_proj {
struct HcclApi {
    decltype(&HcclGetRootInfo) get_root_info = nullptr;
    decltype(&HcclCommInitRootInfoConfig) init_comm = nullptr;
    decltype(&HcclGetHcclBuffer) get_buffer = nullptr;
    decltype(&HcclChannelAcquire) acquire_channels = nullptr;
    decltype(&HcclChannelGetHcclBuffer) get_peer_buffer = nullptr;
    decltype(&HcclCommDestroy) destroy_comm = nullptr;

    explicit operator bool() const
    {
        return get_root_info && init_comm && get_buffer && acquire_channels && get_peer_buffer && destroy_comm;
    }
};

// Resolve the entire API before the first TP readiness vote. An older installation
// must still be able to load the main Torch extension and run unrelated operators.
inline const HcclApi &hccl_api()
{
    static const HcclApi api = [] {
        constexpr int flags = RTLD_NOW | RTLD_LOCAL;
        void *handle = dlopen("libhcomm.so", flags);
        if (handle == nullptr) {
            const char *home = std::getenv("ASCEND_HOME_PATH");
            if (home != nullptr && *home != '\0') {
                handle = dlopen((std::string(home) + "/lib64/libhcomm.so").c_str(), flags);
            }
        }
        if (handle == nullptr) {
            return HcclApi{};
        }

        // Keep the HCOMM handle open for the worker's lifetime. The SDK provides
        // HcclCommConfigInit and HcclChannelDescInit as inline functions.
        HcclApi resolved;
        resolved.get_root_info = reinterpret_cast<decltype(resolved.get_root_info)>(dlsym(handle, "HcclGetRootInfo"));
        resolved.init_comm =
            reinterpret_cast<decltype(resolved.init_comm)>(dlsym(handle, "HcclCommInitRootInfoConfig"));
        resolved.get_buffer = reinterpret_cast<decltype(resolved.get_buffer)>(dlsym(handle, "HcclGetHcclBuffer"));
        resolved.acquire_channels =
            reinterpret_cast<decltype(resolved.acquire_channels)>(dlsym(handle, "HcclChannelAcquire"));
        resolved.get_peer_buffer =
            reinterpret_cast<decltype(resolved.get_peer_buffer)>(dlsym(handle, "HcclChannelGetHcclBuffer"));
        resolved.destroy_comm = reinterpret_cast<decltype(resolved.destroy_comm)>(dlsym(handle, "HcclCommDestroy"));
        return resolved;
    }();
    return api;
}
}  // namespace sgl_kernel_npu::o_proj
