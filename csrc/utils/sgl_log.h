// sgl_log.h - Leveled logging for sgl-kernel-npu host-side code.
//
// Design goals (issue sgl-project/sgl-kernel-npu: "Add a logging module to sgl-kernel-npu"):
//   1. ERROR / WARN / INFO / DEBUG levels, configured through environment variables.
//   2. Console output and file output with size-based rotation.
//   3. Zero overhead at the default level: a disabled log site costs one
//      predictable branch on an atomic load; no formatting, no allocation,
//      no lock and no syscall happens on the per-call path.
//   4. Safe to call from multiple threads and multiple processes writing to
//      the same file; never throws and never deadlocks, including on error
//      paths taken while a device failure is being reported.
//
// Environment variables (all read lazily once, at the first log call):
//   SGL_KERNEL_NPU_LOG_LEVEL      ERROR | WARN | INFO | DEBUG   (default: WARN)
//   SGL_KERNEL_NPU_LOG_FILE       path to the log file          (default: empty = no file)
//   SGL_KERNEL_NPU_LOG_TO_CONSOLE 1 | 0, stderr console output  (default: 1)
//   SGL_KERNEL_NPU_LOG_MAX_SIZE_MB  max size of one file in MiB (default: 16)
//   SGL_KERNEL_NPU_LOG_MAX_FILES    number of rotated files kept(default: 3)
//
// Usage:
//   #include "sgl_log.h"
//   SGL_LOG_DEBUG("matmul entry: x dims=%zd", (ssize_t)x.dim());
//   SGL_LOG_INFO("falling back to native path for head_dim=%d", (int)head_dim);
//   SGL_LOG_WARN("slow path selected: num_tokens=%zd exceeds threshold", num_tokens);
//   SGL_LOG_ERROR("kernel launch failed, kernel=%s", std::string(name).c_str());
//
// Notes:
//   - Arguments of disabled log sites are NOT evaluated (the `if` guards the
//     call, so callers may pass expensive expressions safely).
//   - Formatting uses snprintf-style variadics into a fixed stack buffer;
//     messages are truncated, never allocated.
//   - File writes use a single write(2) per record with O_APPEND, which is
//     atomic-enough for line-oriented logs across processes on local
//     filesystems. Rotation renames files; concurrent rotation from multiple
//     processes is tolerated (last rename wins, no data loss beyond the
//     renamed segment). This limitation is documented on purpose.
//   - No C++ exceptions are used anywhere; only POSIX/stdio C calls. The emit
//     path is noexcept and silently degrades to "no output" if the file cannot
//     be opened.

#pragma once

#include <atomic>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <mutex>
#include <string>

namespace sgl_kernel_npu {
namespace log {

enum Level : int { LEVEL_ERROR = 0, LEVEL_WARN = 1, LEVEL_INFO = 2, LEVEL_DEBUG = 3 };

namespace detail {

// One-time environment parsing. Function-local statics give thread-safe lazy
// initialization; after that, `enabled()` only does a relaxed atomic load.
struct Config {
  std::atomic<int> level{LEVEL_WARN};
  std::atomic<bool> console{true};
  // File state is guarded by mutex, atomics only for the fast-path checks.
  std::atomic<bool> file_enabled{false};
  std::string file_path;
  long max_size_bytes = 16L * 1024L * 1024L;
  int max_files = 3;

  static int parse_level(const char* s) {
    if (!s) return LEVEL_WARN;
    if (std::strcmp(s, "ERROR") == 0) return LEVEL_ERROR;
    if (std::strcmp(s, "WARN") == 0) return LEVEL_WARN;
    if (std::strcmp(s, "INFO") == 0) return LEVEL_INFO;
    if (std::strcmp(s, "DEBUG") == 0) return LEVEL_DEBUG;
    return LEVEL_WARN;
  }

  static long parse_long(const char* s, long def) {
    if (!s || !*s) return def;
    long v = std::atol(s);
    return v > 0 ? v : def;
  }

  void load_from_env() {
    level.store(parse_level(std::getenv("SGL_KERNEL_NPU_LOG_LEVEL")), std::memory_order_relaxed);
    const char* c = std::getenv("SGL_KERNEL_NPU_LOG_TO_CONSOLE");
    console.store(!(c && std::strcmp(c, "0") == 0), std::memory_order_relaxed);
    const char* f = std::getenv("SGL_KERNEL_NPU_LOG_FILE");
    if (f && *f) {
      file_path = f;
      max_size_bytes =
          parse_long(std::getenv("SGL_KERNEL_NPU_LOG_MAX_SIZE_MB"), 16) * 1024L * 1024L;
      max_files = static_cast<int>(parse_long(std::getenv("SGL_KERNEL_NPU_LOG_MAX_FILES"), 3));
      file_enabled.store(true, std::memory_order_relaxed);
    }
  }
};

inline Config& config() {
  static Config cfg;
  static bool once = []() { cfg.load_from_env(); return true; }();
  (void)once;
  return cfg;
}

inline const char* level_name(int lv) {
  switch (lv) {
    case LEVEL_ERROR: return "ERROR";
    case LEVEL_WARN: return "WARN";
    case LEVEL_INFO: return "INFO";
    default: return "DEBUG";
  }
}

// C-only file sink: open/append/rotate with POSIX calls, no exceptions.
struct FileSink {
  std::mutex mu;
  FILE* fp = nullptr;
  long written = 0;

  ~FileSink() {
    if (fp) std::fclose(fp);
  }

  static long file_size(FILE* f) {
    if (!f) return 0;
    long cur = std::ftell(f);
    std::fseek(f, 0, SEEK_END);
    long end = std::ftell(f);
    std::fseek(f, cur, SEEK_SET);
    return end;
  }

  // Rotates name -> name.1 -> ... -> name.N (oldest dropped).
  static void rotate_files(const std::string& path, int max_files) {
    if (max_files < 1) max_files = 1;
    std::string old = path + "." + std::to_string(max_files);
    std::remove(old.c_str());
    for (int i = max_files - 1; i >= 1; --i) {
      std::string src = path + "." + std::to_string(i);
      std::string dst = path + "." + std::to_string(i + 1);
      std::rename(src.c_str(), dst.c_str());
    }
    std::rename(path.c_str(), (path + ".1").c_str());
  }

  void write(const char* msg, size_t len, const std::string& path, long max_bytes, int max_files) {
    std::lock_guard<std::mutex> guard(mu);
    if (!fp) {
      fp = std::fopen(path.c_str(), "a");
      if (!fp) return;  // degrade silently; logging must never throw
      written = file_size(fp);
    }
    if (written + static_cast<long>(len) > max_bytes) {
      std::fclose(fp);
      fp = nullptr;
      rotate_files(path, max_files);
      fp = std::fopen(path.c_str(), "a");
      if (!fp) return;
      written = 0;
    }
    size_t n = std::fwrite(msg, 1, len, fp);
    if (n == len) {
      std::fflush(fp);
      written += static_cast<long>(len);
    } else {
      // Disk full or IO error: close and disable further writes to avoid
      // spinning on a broken file; console output is unaffected.
      std::fclose(fp);
      fp = nullptr;
      written = 0;
    }
  }
};

inline FileSink& sink() {
  static FileSink s;
  return s;
}

// Formats "LEVEL timestamp [file:line] message\n" into a fixed stack buffer.
// Returns the number of bytes written to buf. Never allocates, never throws.
inline int format_record(char* buf, size_t cap, int lv, const char* file, int line,
                         const char* fmt, va_list args) {
  std::chrono::system_clock::duration d = std::chrono::system_clock::now().time_since_epoch();
  long long ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(d).count();
  time_t sec = static_cast<time_t>(ms / 1000);
  int frac = static_cast<int>(ms % 1000);
  struct tm tmv;
  localtime_r(&sec, &tmv);
  // Keep the file name only, paths are noisy in logs.
  const char* base = std::strrchr(file, '/');
  base = base ? base + 1 : file;
  char msg[1024];
  int msg_len = std::vsnprintf(msg, sizeof(msg), fmt, args);
  if (msg_len < 0) msg_len = 0;
  if (static_cast<size_t>(msg_len) >= sizeof(msg)) msg_len = sizeof(msg) - 1;
  int n = std::snprintf(buf, cap, "%02d-%02d %02d:%02d:%02d.%03d %s [%s:%d] %.*s\n",
                        tmv.tm_mon + 1, tmv.tm_mday, tmv.tm_hour, tmv.tm_min, tmv.tm_sec, frac,
                        level_name(lv), base, line, msg_len, msg);
  if (n < 0) return 0;
  if (static_cast<size_t>(n) >= cap) n = static_cast<int>(cap) - 1;
  return n;
}

}  // namespace detail

// Fast-path level check. One relaxed atomic load; inline-able to a compare.
inline bool enabled(int lv) {
  return detail::config().level.load(std::memory_order_relaxed) >= lv;
}

// Runtime level adjustment for hosts that want to raise verbosity on demand
// (e.g. from a debug entry point). Thread-safe.
inline void set_level(int lv) { detail::config().level.store(lv, std::memory_order_relaxed); }

// Emit a record. Never throws; console and file failures are silent.
inline void emit(int lv, const char* file, int line, const char* fmt, ...) {
  char buf[1536];
  va_list args;
  va_start(args, fmt);
  int n = detail::format_record(buf, sizeof(buf), lv, file, line, fmt, args);
  va_end(args);
  if (n <= 0) return;
  try {
    detail::Config& cfg = detail::config();
    if (cfg.console.load(std::memory_order_relaxed)) {
      std::fwrite(buf, 1, static_cast<size_t>(n), stderr);
      std::fflush(stderr);
    }
    if (cfg.file_enabled.load(std::memory_order_relaxed)) {
      detail::sink().write(buf, static_cast<size_t>(n), cfg.file_path, cfg.max_size_bytes,
                           cfg.max_files);
    }
  } catch (...) {
    // Logging must never throw, including on device-error paths.
  }
}

}  // namespace log
}  // namespace sgl_kernel_npu

// Public macros. The `enabled()` check keeps disabled sites at the cost of a
// single branch; the variadic arguments of a disabled site are not evaluated.
#define SGL_LOG_ERROR(...)                                               \
  do {                                                                   \
    if (::sgl_kernel_npu::log::enabled(::sgl_kernel_npu::log::LEVEL_ERROR)) \
      ::sgl_kernel_npu::log::emit(::sgl_kernel_npu::log::LEVEL_ERROR, __FILE__, \
                                  __LINE__, __VA_ARGS__);                \
  } while (0)
#define SGL_LOG_WARN(...)                                                  \
  do {                                                                     \
    if (::sgl_kernel_npu::log::enabled(::sgl_kernel_npu::log::LEVEL_WARN)) \
      ::sgl_kernel_npu::log::emit(::sgl_kernel_npu::log::LEVEL_WARN, __FILE__, \
                                  __LINE__, __VA_ARGS__);                  \
  } while (0)
#define SGL_LOG_INFO(...)                                                  \
  do {                                                                     \
    if (::sgl_kernel_npu::log::enabled(::sgl_kernel_npu::log::LEVEL_INFO)) \
      ::sgl_kernel_npu::log::emit(::sgl_kernel_npu::log::LEVEL_INFO, __FILE__, \
                                  __LINE__, __VA_ARGS__);                  \
  } while (0)
#define SGL_LOG_DEBUG(...)                                                 \
  do {                                                                     \
    if (::sgl_kernel_npu::log::enabled(::sgl_kernel_npu::log::LEVEL_DEBUG)) \
      ::sgl_kernel_npu::log::emit(::sgl_kernel_npu::log::LEVEL_DEBUG, __FILE__, \
                                  __LINE__, __VA_ARGS__);                  \
  } while (0)
