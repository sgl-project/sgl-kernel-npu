// SPDX-License-Identifier: Apache-2.0
// Minimal definition of Mc2Hcom::MC2HcomTopology::CommGetHcclBufferByGroup for
// mc2_exception_dump.h. Upstream implements it inside mc2_hcom_topo_info.cpp,
// which pulls in the whole mc2/common host library. The behavior is identical:
// resolve HcomGetCommHandleByGroup / HcclCommGetHandleWithName and
// HcclGetHcclBuffer from libhccl_fwk.so once and keep the handle open.

#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#include <string>

#include "mc2_hcom_topo_info.h"
#include "mc2_log.h"
#if __has_include("version/asc_devkit_version.h")
#include "version/asc_devkit_version.h"
#endif

namespace Mc2Hcom {
namespace {
using GetCommHandleFn = HcclResult (*)(const char *, HcclComm *);
using GetHcclBufferFn = HcclResult (*)(HcclComm, void **, uint64_t *);

struct HcclBufferApi {
    GetCommHandleFn get_comm_handle = nullptr;
    GetHcclBufferFn get_hccl_buffer = nullptr;
};

const HcclBufferApi &GetHcclBufferApi()
{
    static const HcclBufferApi api = [] {
        HcclBufferApi resolved;
        const char *ascend_home = std::getenv("ASCEND_HOME_PATH");
        std::string lib_path = "libhccl_fwk.so";
        if (ascend_home != nullptr) {
#if defined(__x86_64__)
            lib_path = std::string(ascend_home) + "/x86_64-linux/lib64/libhccl_fwk.so";
#elif defined(__aarch64__)
            lib_path = std::string(ascend_home) + "/aarch64-linux/lib64/libhccl_fwk.so";
#endif
        }
        void *handle = dlopen(lib_path.c_str(), RTLD_LAZY | RTLD_NOLOAD);
        if (handle == nullptr) {
            handle = dlopen(lib_path.c_str(), RTLD_LAZY);
        }
        if (handle == nullptr) {
            handle = dlopen("libhccl_fwk.so", RTLD_LAZY);
        }
        if (handle == nullptr) {
            OP_LOGE_WITHOUT_REPORT("MegaMoe", "Failed to load libhccl_fwk.so: %s", dlerror());
            return resolved;
        }
#if defined(ASC_DEVKIT_VERSION_NUM) && (ASC_DEVKIT_VERSION_NUM >= 90000000)
        const char *get_handle_name = "HcclCommGetHandleWithName";
#else
        const char *get_handle_name = "HcomGetCommHandleByGroup";
#endif
        resolved.get_comm_handle = reinterpret_cast<GetCommHandleFn>(dlsym(handle, get_handle_name));
        if (resolved.get_comm_handle == nullptr) {
            resolved.get_comm_handle = reinterpret_cast<GetCommHandleFn>(dlsym(handle, "HcomGetCommHandleByGroup"));
        }
        resolved.get_hccl_buffer = reinterpret_cast<GetHcclBufferFn>(dlsym(handle, "HcclGetHcclBuffer"));
        return resolved;
    }();
    return api;
}
}  // namespace

HcclResult MC2HcomTopology::CommGetHcclBufferByGroup(const char *group, void **buffer, uint64_t *size)
{
    if (group == nullptr || buffer == nullptr || size == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT("MegaMoe", "group, buffer, size");
        return HCCL_E_PTR;
    }
    const HcclBufferApi &api = GetHcclBufferApi();
    if (api.get_comm_handle == nullptr || api.get_hccl_buffer == nullptr) {
        OP_LOGE_WITHOUT_REPORT("MegaMoe", "Failed to resolve HCCL buffer symbols from libhccl_fwk.so");
        return HCCL_E_PTR;
    }
    HcclComm comm = nullptr;
    HcclResult ret = api.get_comm_handle(group, &comm);
    if (ret != HCCL_SUCCESS || comm == nullptr) {
        OP_LOGE_WITHOUT_REPORT("MegaMoe", "Failed to get HCCL comm handle for group %s", group);
        return ret != HCCL_SUCCESS ? ret : HCCL_E_PTR;
    }
    ret = api.get_hccl_buffer(comm, buffer, size);
    if (ret != HCCL_SUCCESS) {
        OP_LOGE_WITHOUT_REPORT("MegaMoe", "Failed to get HCCL buffer for group %s", group);
    }
    return ret;
}

}  // namespace Mc2Hcom
