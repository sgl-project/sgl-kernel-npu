// Licensed under the BSD 3-Clause License.
// Leveled logging for sgl-kernel-npu host-side operator code.
//
// Design goals (issue Ascend/sglang#1431):
//  - ERROR / WARN / INFO / DEBUG, configured through environment variables.
//  - Console and/or file output, size-based rotation with retained count.
//  - Zero measurable overhead at the default level: a disabled statement
//    costs one relaxed atomic load and one compare; message formatting,
//    allocation and locking happen only when the level is enabled.
//  - Safe from multiple threads and multiple processes writing one file:
//    rotation is serialized across processes by flock on a fixed
//    "<file>.lock" sidecar (never renamed), held from open to close.
//  - Never throws and never deadlocks on a kernel call path; usable from
//    error paths after a device error (host-side only, no device calls).
//
// Environment variables:
//  SGL_KERNEL_NPU_LOG_LEVEL      ERROR|WARN|INFO|DEBUG|OFF   (default WARN)
//  SGL_KERNEL_NPU_LOG_FILE       path; empty/unset = no file output
//  SGL_KERNEL_NPU_LOG_CONSOLE    1|0                          (default 1)
//  SGL_KERNEL_NPU_LOG_MAX_BYTES  rotation threshold           (default 10 MiB)
//  SGL_KERNEL_NPU_LOG_MAX_FILES  retained rotated files       (default 3)
//
// Usage:
//  SGL_LOG_DEBUG("layer_norm") << "shape=" << x.sizes() << " dtype=" << x.dtype();
//  SGL_LOG_WARN("mla") << "falling back to slow path: " << reason;
//  SGL_LOG_ERROR("layer_norm") << "aclnn failed, status=" << status;
//  TORCH_CHECK(status == ACL_SUCCESS, ...);  // existing text unchanged
//
// Compile-time stripping: define SGL_LOG_COMPILE_LEVEL to the maximum level
// compiled in (0=OFF..4=DEBUG, default 4). Statements above it expand to
// nothing, including their arguments.

#ifndef SGL_KERNEL_NPU_LOGGING_H
#define SGL_KERNEL_NPU_LOGGING_H

#include <atomic>
#include <cstdint>
#include <memory>
#include <sstream>
#include <string>

namespace sgl_kernel_npu {
namespace logging {

enum class Level : int { kOff = 0, kError = 1, kWarn = 2, kInfo = 3, kDebug = 4 };

// Cached level, refreshed from the environment on first use and whenever
// ReloadConfigFromEnv() is called. Relaxed load on the hot path.
std::atomic<int>& LevelCache() noexcept;

inline bool Enabled(Level level) noexcept {
    return static_cast<int>(level) <= LevelCache().load(std::memory_order_relaxed);
}

// Re-read environment variables (level, file, console, rotation).
// Safe to call concurrently with logging; intended for tests and for
// processes that change the environment after start-up.
void ReloadConfigFromEnv() noexcept;

// Write one pre-formatted record. Never throws.
void Write(Level level, const char* tag, const std::string& message) noexcept;

// RAII stream: accumulates into a string, flushes on destruction.
// The whole log expression is exception-proof: construction, stream
// insertion (including a throwing operator<< on a user type, or
// std::bad_alloc while formatting) and the final write are all caught
// internally, so a logging failure can never mask the operator's own
// error (e.g. the TORCH_CHECK that follows an SGL_LOG_ERROR).
class LogStream {
public:
    LogStream(Level level, const char* tag) noexcept : level_(level), tag_(tag) {
        try {
            stream_ = std::make_unique<std::ostringstream>();
        } catch (...) {
            stream_.reset();  // record dropped; never throw
        }
    }
    ~LogStream() noexcept {
        try {
            if (stream_) Write(level_, tag_, stream_->str());
        } catch (...) {
            // Logging must never propagate into a kernel call path.
        }
    }
    LogStream(const LogStream&) = delete;
    LogStream& operator=(const LogStream&) = delete;

    template <typename T>
    LogStream& operator<<(const T& value) noexcept {
        try {
            if (stream_) *stream_ << value;
        } catch (...) {
            stream_.reset();  // drop the record, keep the call path clean
        }
        return *this;
    }

private:
    Level level_;
    const char* tag_;
    std::unique_ptr<std::ostringstream> stream_;
};

}  // namespace logging
}  // namespace sgl_kernel_npu

#ifndef SGL_LOG_COMPILE_LEVEL
#define SGL_LOG_COMPILE_LEVEL 4
#endif

// The `if (!Enabled) {} else` form guarantees stream arguments are not
// evaluated when the level is disabled.
#define SGL_LOG_IMPL(level, tag)                                              \
    if (!::sgl_kernel_npu::logging::Enabled(level)) {                         \
    } else                                                                    \
        ::sgl_kernel_npu::logging::LogStream(level, tag)

#if SGL_LOG_COMPILE_LEVEL >= 1
#define SGL_LOG_ERROR(tag) SGL_LOG_IMPL(::sgl_kernel_npu::logging::Level::kError, tag)
#else
#define SGL_LOG_ERROR(tag) if (true) {} else std::ostringstream()
#endif
#if SGL_LOG_COMPILE_LEVEL >= 2
#define SGL_LOG_WARN(tag) SGL_LOG_IMPL(::sgl_kernel_npu::logging::Level::kWarn, tag)
#else
#define SGL_LOG_WARN(tag) if (true) {} else std::ostringstream()
#endif
#if SGL_LOG_COMPILE_LEVEL >= 3
#define SGL_LOG_INFO(tag) SGL_LOG_IMPL(::sgl_kernel_npu::logging::Level::kInfo, tag)
#else
#define SGL_LOG_INFO(tag) if (true) {} else std::ostringstream()
#endif
#if SGL_LOG_COMPILE_LEVEL >= 4
#define SGL_LOG_DEBUG(tag) SGL_LOG_IMPL(::sgl_kernel_npu::logging::Level::kDebug, tag)
#else
#define SGL_LOG_DEBUG(tag) if (true) {} else std::ostringstream()
#endif

#endif  // SGL_KERNEL_NPU_LOGGING_H
