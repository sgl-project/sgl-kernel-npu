// Standalone unit tests for sgl_log.h (no torch, no NPU required).
//
// The logging config is parsed lazily once per process, so each scenario runs
// in a fresh process invocation: `test_sgl_log <case>`. A shell driver
// sets environment variables per case and checks outputs.
//
// Cases:
//   default_level   - default WARN: INFO/DEBUG sites emit nothing
//   level_filter    - DEBUG level: all levels emitted, order and prefixes OK
//   console_off     - TO_CONSOLE=0: stderr stays empty
//   file_output     - records land in the file with level and source tags
//   rotation        - file rotates at MAX_SIZE_MB, keeps MAX_FILES rotated
//                     segments plus the active file
//   threads         - concurrent writers lose no records (big file cap)
//   processes       - 4 forked children writing the same file keep all lines
//   processes_rot   - same, with a payload large enough to force rotations
//   runtime_set_level - set_level(INFO) takes effect at runtime
//   lazy_args       - disabled sites do not evaluate their arguments
//   interleaved     - a foreign append between records must not slip past
//                     the rotation threshold on a stale cached size

#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "sgl_log.h"

using sgl_kernel_npu::log::LEVEL_DEBUG;
using sgl_kernel_npu::log::LEVEL_ERROR;
using sgl_kernel_npu::log::LEVEL_INFO;
using sgl_kernel_npu::log::LEVEL_WARN;

namespace {

int failures = 0;

void check(bool ok, const char* what) {
  if (!ok) {
    std::printf("FAIL: %s\n", what);
    ++failures;
  } else {
    std::printf("ok: %s\n", what);
  }
}

std::string read_file(const char* path) {
  FILE* f = std::fopen(path, "rb");
  if (!f) return "";
  std::string out;
  char buf[4096];
  size_t n;
  while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) out.append(buf, n);
  std::fclose(f);
  return out;
}

size_t count_lines(const char* path) {
  std::string s = read_file(path);
  return static_cast<size_t>(std::count(s.begin(), s.end(), '\n'));
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::printf("usage: test_sgl_log <case>\n");
    return 2;
  }
  std::string kase = argv[1];

  if (kase == "default_level") {
    // Default WARN: DEBUG/INFO calls must not reach stderr.
    SGL_LOG_DEBUG("debug should be dropped");
    SGL_LOG_INFO("info should be dropped");
    SGL_LOG_WARN("warn passes");
  } else if (kase == "runtime_set_level") {
    // Runtime level reconfiguration: INFO dropped at the default WARN
    // level, passes after set_level(INFO).
    SGL_LOG_INFO("before set-level should be dropped");
    sgl_kernel_npu::log::set_level(
        sgl_kernel_npu::log::LEVEL_INFO);
    SGL_LOG_INFO("after set-level passes");
  } else if (kase == "level_filter") {
    SGL_LOG_ERROR("e-message");
    SGL_LOG_WARN("w-message");
    SGL_LOG_INFO("i-message");
    SGL_LOG_DEBUG("d-message");
  } else if (kase == "console_off") {
    SGL_LOG_ERROR("should not appear");
  } else if (kase == "file_output") {
    SGL_LOG_ERROR("to-file-error");
    SGL_LOG_DEBUG("to-file-debug");
  } else if (kase == "rotation") {
    for (int i = 0; i < 60000; ++i) SGL_LOG_DEBUG("rotation payload line %d aaaaaaaaaaaaaaaaaaaaaaaaaa", i);
  } else if (kase == "threads") {
    std::atomic<int> go{0};
    std::vector<std::thread> ts;
    for (int t = 0; t < 4; ++t)
      ts.emplace_back([&go]() {
        while (go.load() == 0) {}
        for (int i = 0; i < 5000; ++i) SGL_LOG_ERROR("thread line %d", i);
      });
    go.store(1);
    for (auto& t : ts) t.join();
  } else if (kase == "processes") {
    // Spawned by the driver with SGL_KERNEL_NPU_LOG_FILE set; children write
    // concurrently to the same file.
    for (int i = 0; i < 2000; ++i) SGL_LOG_ERROR("proc line %d", i);
    return failures == 0 ? 0 : 1;
  } else if (kase == "processes_rot") {
    // Same concurrent-children setup, but each child writes 20000 records
    // (~1.3 MB) so several rotations happen at the driver's 1 MiB threshold;
    // run_tests.sh case 9 uses this to exercise cross-process rotation.
    for (int i = 0; i < 20000; ++i) SGL_LOG_ERROR("proc line %d", i);
    return failures == 0 ? 0 : 1;
  } else if (kase == "lazy_args") {
    // Disabled site must not evaluate its arguments.
    int evaluations = 0;
    auto arg = [&evaluations]() { ++evaluations; return 1; };
    SGL_LOG_DEBUG("x=", arg());
    check(evaluations == 0, "disabled site does not evaluate arguments");
    SGL_LOG_ERROR("y=", arg());
    check(evaluations == 1, "enabled site evaluates arguments");
    return failures == 0 ? 0 : 1;
  } else if (kase == "interleaved") {
    // Exact-limit interleave: a foreign writer appends to the same file
    // between our records without rotating (simulated by a raw append on a
    // separate handle). The rotation decision must use the file's real size;
    // a stale cached counter would let the next record slip past the
    // threshold (no rotation, active file over the limit).
    const char* path = std::getenv("SGL_KERNEL_NPU_LOG_FILE");
    if (!path || !*path) {
      std::printf("FAIL: interleaved requires SGL_KERNEL_NPU_LOG_FILE\n");
      return 1;
    }
    // ~7900 records at ~126 bytes each ≈ 0.97 MB, under the 1 MiB threshold.
    for (int i = 0; i < 7900; ++i)
      SGL_LOG_ERROR("fill %012d aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", i);
    struct stat fill_st;
    stat(path, &fill_st);
    FILE* other = std::fopen(path, "a");  // foreign append: same inode, no rotation
    if (other) {
      for (int i = 0; i < 800; ++i)
        std::fputs("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\n", other);
      std::fclose(other);
    }
    // ~90 KB foreign bytes (800 x 113 B) put the real size just over the
    // threshold while
    // the sink's cached counter is still under it; this record must rotate.
    SGL_LOG_ERROR("final record after a foreign append");
    struct stat active;
    bool have_seg1 = stat((std::string(path) + ".1").c_str(), &active) == 0;
    check(have_seg1, "rotation triggered after foreign append");
    bool have_active = stat(path, &active) == 0;
    check(!have_active || active.st_size <= 1048576L + 4096L,
          "active file stays within the threshold");
    std::printf("interleaved: fill_size=%ld\n", static_cast<long>(fill_st.st_size));
    return failures == 0 ? 0 : 1;
  } else {
    std::printf("unknown case\n");
    return 2;
  }
  return failures == 0 ? 0 : 1;
}
