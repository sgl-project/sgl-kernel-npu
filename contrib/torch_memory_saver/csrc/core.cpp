#include "core.h"
#include "api_forwarder.h"
#include "utils.h"
#include <map>
#include <string>

TorchMemorySaver::TorchMemorySaver() {}

TorchMemorySaver &TorchMemorySaver::instance() {
  static TorchMemorySaver instance;
  return instance;
}

aclError TorchMemorySaver::malloc(void **ptr, int device, size_t size,
                                  const std::string &tag,
                                  const bool enable_cpu_backup) {
  aclrtDrvMemHandle allocHandle;
  size_t alloc_size = CANNUtils::cann_mem_create(&allocHandle, size, device);
  int ret = aclrtReserveMemAddress(ptr, alloc_size, 0, nullptr, 0);
  SIMPLE_CHECK(ret == ACL_SUCCESS, "aclrtReserveMemAddress failed");
  ret = aclrtMapMem(*ptr, alloc_size, 0, allocHandle, 0);
  SIMPLE_CHECK(ret == ACL_SUCCESS, "aclrtMapMem failed");
  {
    const std::lock_guard<std::mutex> lock(allocator_metadata_mutex_);
    allocation_metadata_.emplace(
        *ptr, AllocationMetadata{alloc_size, device, allocHandle, tag,
                                 enable_cpu_backup, nullptr, false});
  }
#ifdef TMS_DEBUG_LOG
  std::cout << "[torch_memory_saver.cpp] TorchMemorySaver.cuda_malloc "
            << " ptr=" << ptr << " *ptr=" << *ptr << " size=" << size
            << " allocHandle=" << allocHandle << " tag=" << tag << std::endl;
#endif
  return ACL_SUCCESS;
}

aclError TorchMemorySaver::free(void *ptr) {
  AllocationMetadata metadata;
  {
    const std::lock_guard<std::mutex> lock(allocator_metadata_mutex_);
    if (allocation_metadata_.count(ptr) == 0) {
      return APIForwarder::call_real_aclrt_free(ptr);
    }
    metadata = allocation_metadata_[ptr];
    allocation_metadata_.erase(ptr);
  }

  static constexpr int32_t kSyncTimeoutMs = 3000;
  int ret = aclrtSynchronizeDeviceWithTimeout(kSyncTimeoutMs);
  SIMPLE_CHECK(ret == ACL_SUCCESS, "aclrtSynchronizeDeviceWithTimeout failed.");
  if (!metadata.is_paused) {
    // A paused allocation is already unmapped and its physical pages are
    // already released; only the virtual reservation and cpu_backup remain.
    ret = aclrtUnmapMem(ptr);
    SIMPLE_CHECK(ret == ACL_SUCCESS, "aclrtUnmapMem failed.");
    ret = aclrtFreePhysical(metadata.allocHandle);
    SIMPLE_CHECK(ret == ACL_SUCCESS, "aclrtFreePhysical failed.");
  }
  ret = aclrtReleaseMemAddress(ptr);
  SIMPLE_CHECK(ret == ACL_SUCCESS, "aclrtReleaseMemAddress failed.");

  if (nullptr != metadata.cpu_backup) {
    ret = aclrtFreeHost(metadata.cpu_backup);
    SIMPLE_CHECK(ret == ACL_SUCCESS, "aclrtFreeHost failed.");
    metadata.cpu_backup = nullptr;
  }

#ifdef TMS_DEBUG_LOG
  std::cout << "[torch_memory_saver.cpp] TorchMemorySaver.cuda_free "
            << " ptr=" << ptr << " metadata.size=" << metadata.size
            << " metadata.allocHandle=" << metadata.allocHandle
            << " tag=" << metadata.tag << std::endl;
#endif
  return ACL_SUCCESS;
}

void TorchMemorySaver::pause(const std::string &tag) {
  const std::lock_guard<std::mutex> lock(allocator_metadata_mutex_);

  // Wait for in-flight kernels before backing up
  static constexpr int32_t kSyncTimeoutMs = 3000;
  int sync_ret = aclrtSynchronizeDeviceWithTimeout(kSyncTimeoutMs);
  SIMPLE_CHECK(sync_ret == ACL_SUCCESS,
               "aclrtSynchronizeDeviceWithTimeout failed.");

  const bool debug_stats = get_bool_env_var("TMS_DEBUG_STATS");
  size_t matched_count = 0;
  size_t matched_bytes = 0;
  for (auto it = allocation_metadata_.begin(); it != allocation_metadata_.end();
       ++it) {
    void *ptr = it->first;
    AllocationMetadata &metadata = it->second;
    if (!tag.empty() && metadata.tag != tag) {
      continue;
    }
    if (metadata.is_paused) {
      continue;
    }
    if (debug_stats) {
      ++matched_count;
      matched_bytes += metadata.size;
    }

    if (metadata.enable_cpu_backup) {
      if (nullptr == metadata.cpu_backup) {
        int ret = aclrtMallocHost(&metadata.cpu_backup, metadata.size);
        SIMPLE_CHECK(ret == ACL_SUCCESS, "aclrtMallocHost failed.");
      }
      SIMPLE_CHECK(metadata.cpu_backup != nullptr,
                   "cpu_backup should not be nullptr");
      int ret = aclrtMemcpy(metadata.cpu_backup, metadata.size, ptr,
                            metadata.size, ACL_MEMCPY_DEVICE_TO_HOST);
      SIMPLE_CHECK(ret == ACL_SUCCESS, "aclrtMemcpy D2H failed.");
    }

    int ret = aclrtUnmapMem(ptr);
    SIMPLE_CHECK(ret == ACL_SUCCESS, "aclrtUnmapMem failed.");
    ret = aclrtFreePhysical(metadata.allocHandle);
    SIMPLE_CHECK(ret == ACL_SUCCESS, "aclrtFreePhysical failed.");
    metadata.is_paused = true;

#ifdef TMS_DEBUG_LOG
    std::cout << "[torch_memory_saver.cpp] TorchMemorySaver.pause"
              << " ptr=" << ptr << " metadata.size=" << metadata.size
              << " metadata.allocHandle=" << metadata.allocHandle
              << " tag=" << metadata.tag << " filter_tag=" << tag
              << " metadata.enable_cpu_backup=" << metadata.enable_cpu_backup
              << std::endl;

#endif
  }
  if (debug_stats) {
    std::map<std::string, std::pair<size_t, size_t>> per_tag;
    size_t total_count = 0;
    size_t total_bytes = 0;
    for (auto it = allocation_metadata_.begin();
         it != allocation_metadata_.end(); ++it) {
      const AllocationMetadata &m = it->second;
      ++total_count;
      total_bytes += m.size;
      auto &entry = per_tag[m.tag];
      ++entry.first;
      entry.second += m.size;
    }
    std::cerr << "[torch_memory_saver.cpp] pause tag='" << tag
              << "' matched_count=" << matched_count
              << " matched_bytes=" << matched_bytes
              << " total_count=" << total_count
              << " total_bytes=" << total_bytes << std::endl;
    for (const auto &kv : per_tag) {
      std::cerr << "[torch_memory_saver.cpp]   tag='" << kv.first
                << "' count=" << kv.second.first
                << " bytes=" << kv.second.second << std::endl;
    }
  }
}

void TorchMemorySaver::resume(const std::string &tag) {
  const std::lock_guard<std::mutex> lock(allocator_metadata_mutex_);
  const bool debug_stats = get_bool_env_var("TMS_DEBUG_STATS");
  size_t matched_count = 0;
  size_t matched_bytes = 0;

  for (auto it = allocation_metadata_.begin(); it != allocation_metadata_.end();
       ++it) {
    void *ptr = it->first;
    AllocationMetadata &metadata = it->second;

    if (!tag.empty() && metadata.tag != tag) {
      continue;
    }
    if (!metadata.is_paused) {
      continue;
    }
    if (debug_stats) {
      ++matched_count;
      matched_bytes += metadata.size;
    }

    aclrtDrvMemHandle newAllocHandle;
    metadata.size = CANNUtils::cann_mem_create(&newAllocHandle, metadata.size,
                                               metadata.device);

    int ret = aclrtMapMem(ptr, metadata.size, 0, newAllocHandle, 0);
    SIMPLE_CHECK(ret == ACL_SUCCESS, "aclrtMapMem failed.");

    if (metadata.enable_cpu_backup) {
      SIMPLE_CHECK(metadata.cpu_backup != nullptr,
                   "cpu_backup should not be nullptr");
      // TODO may use cudaMemcpyAsync if needed
      ret = aclrtMemcpy(ptr, metadata.size, metadata.cpu_backup, metadata.size,
                        ACL_MEMCPY_HOST_TO_DEVICE);
      SIMPLE_CHECK(ret == ACL_SUCCESS, "aclrtMemcpy H2D failed.");
      // maybe we can free host memory if needed (currently keep it there to
      // reduce re-alloc time)
    }

#ifdef TMS_DEBUG_LOG
    std::cout << "[torch_memory_saver.cpp] TorchMemorySaver.resume"
              << " ptr=" << ptr << " metadata.size=" << metadata.size
              << " (old)metadata.allocHandle=" << metadata.allocHandle
              << " (new)newAllocHandle=" << newAllocHandle
              << " tag=" << metadata.tag << " filter_tag=" << tag
              << " metadata.enable_cpu_backup=" << metadata.enable_cpu_backup
              << std::endl;
#endif

    metadata.allocHandle = newAllocHandle;
    metadata.is_paused = false;
  }
  if (debug_stats) {
    std::cerr << "[torch_memory_saver.cpp] resume tag='" << tag
              << "' matched_count=" << matched_count
              << " matched_bytes=" << matched_bytes << std::endl;
  }
}
