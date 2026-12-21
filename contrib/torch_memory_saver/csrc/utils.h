#pragma once
#include <acl/acl.h>
#include <iostream>

// #define TMS_DEBUG_LOG

// Cannot use pytorch (libc10.so) since LD_PRELOAD happens earlier than `import
// torch` Thus copy from torch Macros.h
#if defined(__GNUC__) || defined(__ICL) || defined(__clang__)
#define C10_LIKELY(expr) (__builtin_expect(static_cast<bool>(expr), 1))
#define C10_UNLIKELY(expr) (__builtin_expect(static_cast<bool>(expr), 0))
#else
#define C10_LIKELY(expr) (expr)
#define C10_UNLIKELY(expr) (expr)
#endif

#define SIMPLE_CHECK(COND, MSG)                                                \
  do {                                                                         \
    if (!(COND)) {                                                             \
      std::cerr << "[torch_memory_saver.cpp] " << MSG << " file=" << __FILE__  \
                << " func=" << __func__ << " line=" << __LINE__ << std::endl;  \
      exit(1);                                                                 \
    }                                                                          \
  } while (false)

namespace CANNUtils {
static size_t cann_mem_create(aclrtDrvMemHandle *alloc_handle, size_t size,
                              int device) {
  aclrtPhysicalMemProp prop = {};
  prop.allocationType = ACL_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = device;
  prop.memAttr = ACL_HBM_MEM_HUGE;
  prop.reserve = 0;
  prop.handleType = ACL_MEM_HANDLE_TYPE_NONE;

  // aclrtMallocPhysical / aclrtReserveMemAddress / aclrtMapMem all require
  // sizes aligned to the allocation granularity (2 MiB on Ascend HBM).
  // Small allocations (e.g. 32 B) otherwise fail with
  // ACL_ERROR_RT_DRV_INTERNAL_ERROR (507899).
  size_t granularity = 0;
  aclError gran_ret = aclrtMemGetAllocationGranularity(
      &prop, ACL_RT_MEM_ALLOC_GRANULARITY_MINIMUM, &granularity);
  if (gran_ret != ACL_SUCCESS || granularity == 0) {
    granularity = 2 * 1024 * 1024;
  }
  size_t aligned_size = ((size + granularity - 1) / granularity) * granularity;

  aclError ret = aclrtMallocPhysical(alloc_handle, aligned_size, &prop, 0);
  if (ret != ACL_SUCCESS) {
    std::cerr << "[torch_memory_saver.cpp] aclrtMallocPhysical failed"
              << " ret=" << ret << " size=" << size
              << " aligned_size=" << aligned_size << " device=" << device
              << " granularity=" << granularity << std::endl;
  }
  SIMPLE_CHECK(ret == ACL_SUCCESS, "aclrtMallocPhysical failed");
  return aligned_size;
}

static int cann_ctx_get_device() {
  int ans;
  aclError ret = aclrtGetDevice(&ans);
  SIMPLE_CHECK(ret == ACL_SUCCESS, "aclrtGetDevice failed");
  return ans;
}

static int cann_device_get(int device_ordinal) { return device_ordinal; }

} // namespace CANNUtils

inline bool get_bool_env_var(const char *name) {
  const char *env_cstr = std::getenv(name);
  if (env_cstr == nullptr) {
    return false;
  }

  std::string env_str(env_cstr);
  if (env_str == "1" || env_str == "true" || env_str == "TRUE" ||
      env_str == "yes" || env_str == "YES") {
    return true;
  }
  if (env_str == "0" || env_str == "false" || env_str == "FALSE" ||
      env_str == "no" || env_str == "NO") {
    return false;
  }

  std::cerr
      << "[torch_memory_saver.cpp] Unsupported environment variable value "
      << " name=" << name << " value=" << env_str << std::endl;
  return false;
}
