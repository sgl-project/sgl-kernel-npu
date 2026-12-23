#include "core.h"
#include "api_forwarder.h"
#include "utils.h"
#include <algorithm>
#include <cstdlib>
#include <map>
#include <string>

namespace {
// A large backup can exceed the host's page-lock budget. Keep the pinned
// fast path and bound the staging required by synchronous pageable copies.
constexpr size_t kPageableChunk = 64 * 1024 * 1024;

void allocate_backup(AllocationMetadata &m) {
  if (m.cpu_backup != nullptr)
    return;
  if (aclrtMallocHost(&m.cpu_backup, m.size) == ACL_SUCCESS) {
    SIMPLE_CHECK(m.cpu_backup != nullptr, "aclrtMallocHost returned null");
    return;
  }
  m.cpu_backup = nullptr;
  int ret = posix_memalign(&m.cpu_backup, 64, m.size);
  SIMPLE_CHECK(ret == 0 && m.cpu_backup, "Host backup allocation failed");
  m.pageable_backup = true;
}

void copy_backup(const AllocationMetadata &m, void *ptr, aclrtMemcpyKind kind) {
  SIMPLE_CHECK(m.cpu_backup != nullptr, "Missing host backup");
  auto *dst = static_cast<char *>(ptr);
  auto *src = static_cast<char *>(m.cpu_backup);
  if (kind == ACL_MEMCPY_DEVICE_TO_HOST)
    std::swap(dst, src);
  const size_t chunk = m.pageable_backup ? kPageableChunk : m.size;
  for (size_t offset = 0; offset < m.size;) {
    const size_t bytes = std::min(chunk, m.size - offset);
    auto ret = aclrtMemcpy(dst + offset, bytes, src + offset, bytes, kind);
    SIMPLE_CHECK(ret == ACL_SUCCESS, "Host backup transfer failed");
    offset += bytes;
  }
}
} // namespace

TorchMemorySaver::TorchMemorySaver() {}

TorchMemorySaver &TorchMemorySaver::instance() {
  static TorchMemorySaver instance;
  return instance;
}

aclError TorchMemorySaver::malloc(void **ptr, int device, size_t size,
                                  const std::string &tag,
                                  const bool enable_cpu_backup) {
  aclrtDrvMemHandle allocHandle;
  size_t alloc_size = size;
  auto ret = CANNUtils::cann_mem_create(&allocHandle, alloc_size, device);
  if (ret != ACL_SUCCESS) {
    // Let the upstream caching allocator release unused blocks and retry.
    *ptr = nullptr;
    return ret;
  }
  ret = aclrtReserveMemAddress(ptr, alloc_size, 0, nullptr, 0);
  SIMPLE_CHECK(ret == ACL_SUCCESS, "aclrtReserveMemAddress failed");
  ret = aclrtMapMem(*ptr, alloc_size, 0, allocHandle, 0);
  SIMPLE_CHECK(ret == ACL_SUCCESS, "aclrtMapMem failed");
  {
    const std::lock_guard<std::mutex> lock(allocator_metadata_mutex_);
    allocation_metadata_.emplace(
        *ptr, AllocationMetadata{alloc_size, device, allocHandle, tag,
                                 enable_cpu_backup, nullptr});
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
  if (!metadata.paused) {
    ret = aclrtUnmapMem(ptr);
    SIMPLE_CHECK(ret == ACL_SUCCESS, "aclrtUnmapMem failed.");
    ret = aclrtFreePhysical(metadata.allocHandle);
    SIMPLE_CHECK(ret == ACL_SUCCESS, "aclrtFreePhysical failed.");
  }
  ret = aclrtReleaseMemAddress(ptr);
  SIMPLE_CHECK(ret == ACL_SUCCESS, "aclrtReleaseMemAddress failed.");

  if (metadata.pageable_backup) {
    std::free(metadata.cpu_backup);
  } else if (metadata.cpu_backup != nullptr) {
    ret = aclrtFreeHost(metadata.cpu_backup);
    SIMPLE_CHECK(ret == ACL_SUCCESS, "aclrtFreeHost failed.");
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
  const bool debug_stats = get_bool_env_var("TMS_DEBUG_STATS");
  size_t matched_count = 0;
  size_t matched_bytes = 0;
  for (auto it = allocation_metadata_.begin(); it != allocation_metadata_.end();
       ++it) {
    void *ptr = it->first;
    AllocationMetadata &metadata = it->second;
    if (metadata.paused || (!tag.empty() && metadata.tag != tag)) {
      continue;
    }
    if (debug_stats) {
      ++matched_count;
      matched_bytes += metadata.size;
    }

    if (metadata.enable_cpu_backup) {
      allocate_backup(metadata);
      copy_backup(metadata, ptr, ACL_MEMCPY_DEVICE_TO_HOST);
    }

    int ret = aclrtUnmapMem(ptr);
    SIMPLE_CHECK(ret == ACL_SUCCESS, "aclrtUnmapMem failed.");
    ret = aclrtFreePhysical(metadata.allocHandle);
    SIMPLE_CHECK(ret == ACL_SUCCESS, "aclrtFreePhysical failed.");
    metadata.paused = true;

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

    if (!metadata.paused || (!tag.empty() && metadata.tag != tag)) {
      continue;
    }
    if (debug_stats) {
      ++matched_count;
      matched_bytes += metadata.size;
    }

    aclrtDrvMemHandle newAllocHandle;
    size_t size = metadata.size;
    auto ret =
        CANNUtils::cann_mem_create(&newAllocHandle, size, metadata.device);
    SIMPLE_CHECK(ret == ACL_SUCCESS,
                 "aclrtMallocPhysical failed during resume");
    SIMPLE_CHECK(size == metadata.size, "Incompatible mapping size on resume");
    ret = aclrtMapMem(ptr, size, 0, newAllocHandle, 0);
    SIMPLE_CHECK(ret == ACL_SUCCESS, "aclrtMapMem failed during resume");

    if (metadata.enable_cpu_backup) {
      copy_backup(metadata, ptr, ACL_MEMCPY_HOST_TO_DEVICE);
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
    metadata.paused = false;
  }
  if (debug_stats) {
    std::cerr << "[torch_memory_saver.cpp] resume tag='" << tag
              << "' matched_count=" << matched_count
              << " matched_bytes=" << matched_bytes << std::endl;
  }
}
