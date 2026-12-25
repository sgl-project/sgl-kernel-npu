// Licensed under the BSD 3-Clause License  (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Lightweight logging module for sgl-kernel-npu host code.
//
// Features:
//   * Leveled logging: ERROR / WARN / INFO / DEBUG.
//   * Console output (stderr) and file output (append, shared across processes).
//   * Size-triggered log rotation with a configurable retained file count.
//   * Runtime-configurable level, environment-variable configured.
//   * Zero-overhead default: disabled statements compile to a single relaxed
//     atomic load and branch; message arguments (including expensive
//     formatting) are not evaluated.
//   * noexcept end to end: logging never allocates on the hot path, never
//     throws, and never calls into Torch/ACL, so it still works on device
//     error paths.
//
// Environment variables (all optional):
//   SGL_KERNEL_NPU_LOG_LEVEL       ERROR | WARN | INFO | DEBUG (or 0..3)
//                                  default: WARN
//   SGL_KERNEL_NPU_LOG_FILE        path of the log file; appended to, created
//                                  on first write. Unset/empty: no file output.
//   SGL_KERNEL_NPU_LOG_TO_CONSOLE  1/on/true (default) or 0/off/false
//   SGL_KERNEL_NPU_LOG_MAX_SIZE_MB maximum size of one log file before
//                                  rotation, default: 100
//   SGL_KERNEL_NPU_LOG_MAX_FILES   maximum number of retained log files
//                                  including the active one, default: 5
//
// Record format:
//   [YYYY-MM-DD HH:MM:SS.mmm] [LEVEL] [pid=P tid=T] [basename.cpp:line] msg
//
// Header-only; include "sgl_log.h" (csrc/utils is on the include path of the
// kernel extension targets).

#ifndef SGL_KERNEL_NPU_SGL_LOG_H
#define SGL_KERNEL_NPU_SGL_LOG_H

#include <atomic>
#include <cerrno>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <mutex>

#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <unistd.h>
#endif

namespace sglang {
namespace logging {

enum class Level : int
{
    ERROR = 0,
    WARN = 1,
    INFO = 2,
    DEBUG = 3,
};

constexpr int kDefaultLevel = static_cast<int>(Level::WARN);
constexpr unsigned long long kDefaultMaxSizeMB = 100ULL;
constexpr int kDefaultMaxFiles = 5;
constexpr int kMaxAllowedFiles = 1000;
constexpr int kMaxPathLength = 1024;
constexpr size_t kMaxMessageSize = 2048;
constexpr size_t kMaxRecordSize = kMaxMessageSize + 512;

#if defined(__unix__) || defined(__APPLE__)
#if defined(O_NOFOLLOW)
constexpr int kNoFollowOpenFlag = O_NOFOLLOW;
#else
constexpr int kNoFollowOpenFlag = 0;
#endif
#endif

// Global level gate. Disabled log statements only touch this relaxed atomic
// load, which lowers to a plain load on x86/ARM.
inline std::atomic<int> g_level{kDefaultLevel};

struct RuntimeConfig
{
    bool console = true;
    unsigned long long max_bytes = kDefaultMaxSizeMB * 1024ULL * 1024ULL;
    int max_files = kDefaultMaxFiles;
    char file_path[kMaxPathLength] = {0};
};

// Constant-initialized defaults so that an early log emitted from another
// translation unit's static constructor still sees sane settings (console on,
// no file). Environment variables are applied by g_env_initialized below.
inline RuntimeConfig g_config{};

inline const char *LevelName(Level level) noexcept
{
    switch (level) {
        case Level::ERROR:
            return "ERROR";
        case Level::WARN:
            return "WARN";
        case Level::INFO:
            return "INFO";
        case Level::DEBUG:
            return "DEBUG";
    }
    return "INFO";
}

inline bool EqualsIgnoreCase(const char *lhs, const char *rhs) noexcept
{
    if (lhs == nullptr || rhs == nullptr) {
        return false;
    }
    while (*lhs != '\0' && *rhs != '\0') {
        char a = *lhs;
        char b = *rhs;
        if (a >= 'A' && a <= 'Z') {
            a = static_cast<char>(a - 'A' + 'a');
        }
        if (b >= 'A' && b <= 'Z') {
            b = static_cast<char>(b - 'A' + 'a');
        }
        if (a != b) {
            return false;
        }
        ++lhs;
        ++rhs;
    }
    return *lhs == '\0' && *rhs == '\0';
}

// Parses "ERROR"/"WARN"/"WARNING"/"INFO"/"DEBUG" (case-insensitive) or
// "0".."3". Returns false and leaves `out` untouched on invalid input.
inline bool ParseLevel(const char *text, Level &out) noexcept
{
    if (text == nullptr || *text == '\0') {
        return false;
    }
    if (EqualsIgnoreCase(text, "error") || std::strcmp(text, "0") == 0) {
        out = Level::ERROR;
        return true;
    }
    if (EqualsIgnoreCase(text, "warn") || EqualsIgnoreCase(text, "warning") || std::strcmp(text, "1") == 0) {
        out = Level::WARN;
        return true;
    }
    if (EqualsIgnoreCase(text, "info") || std::strcmp(text, "2") == 0) {
        out = Level::INFO;
        return true;
    }
    if (EqualsIgnoreCase(text, "debug") || std::strcmp(text, "3") == 0) {
        out = Level::DEBUG;
        return true;
    }
    return false;
}

inline bool ParseBool(const char *text) noexcept
{
    if (text == nullptr) {
        return true;
    }
    if (EqualsIgnoreCase(text, "0") || EqualsIgnoreCase(text, "false") || EqualsIgnoreCase(text, "off") ||
        EqualsIgnoreCase(text, "no") || EqualsIgnoreCase(text, "disable") || EqualsIgnoreCase(text, "disabled")) {
        return false;
    }
    return true;
}

inline unsigned long long ParsePositiveULL(const char *text, unsigned long long fallback) noexcept
{
    if (text == nullptr || *text == '\0') {
        return fallback;
    }
    // Accept only a non-empty run of decimal digits: reject signs, whitespace
    // and trailing garbage ("10abc", " 5", "-5") instead of silently parsing a
    // prefix.
    for (const char *p = text; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') {
            return fallback;
        }
    }
    errno = 0;
    char *end = nullptr;
    unsigned long long value = std::strtoull(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0' || value == 0) {
        return fallback;
    }
    return value;
}

// Reads the environment into `cfg`. Used both at load time and by
// reload_from_env() for tests / runtime reconfiguration.
inline void LoadEnv(RuntimeConfig &cfg) noexcept
{
    cfg.console = true;
    cfg.max_bytes = kDefaultMaxSizeMB * 1024ULL * 1024ULL;
    cfg.max_files = kDefaultMaxFiles;
    cfg.file_path[0] = '\0';

    const char *to_console = std::getenv("SGL_KERNEL_NPU_LOG_TO_CONSOLE");
    if (to_console != nullptr && *to_console != '\0') {
        cfg.console = ParseBool(to_console);
    }

    const char *log_file = std::getenv("SGL_KERNEL_NPU_LOG_FILE");
    if (log_file != nullptr && *log_file != '\0') {
        const size_t len = std::strlen(log_file);
        if (len < sizeof(cfg.file_path)) {
            std::memcpy(cfg.file_path, log_file, len + 1);
        }
        // Path too long: ignore file output entirely. Truncating could point
        // the logger (and its rotation renames) at an unrelated existing file.
    }

    const char *max_size = std::getenv("SGL_KERNEL_NPU_LOG_MAX_SIZE_MB");
    const unsigned long long size_mb = ParsePositiveULL(max_size, kDefaultMaxSizeMB);
    // Guard against overflow; cap at 1 TiB.
    const unsigned long long capped_mb = size_mb > 1024ULL * 1024ULL ? 1024ULL * 1024ULL : size_mb;
    cfg.max_bytes = capped_mb * 1024ULL * 1024ULL;

    const char *max_files = std::getenv("SGL_KERNEL_NPU_LOG_MAX_FILES");
    unsigned long long files = ParsePositiveULL(max_files, static_cast<unsigned long long>(kDefaultMaxFiles));
    if (files > static_cast<unsigned long long>(kMaxAllowedFiles)) {
        files = static_cast<unsigned long long>(kMaxAllowedFiles);
    }
    cfg.max_files = static_cast<int>(files);
}

inline int ParseEnvLevel() noexcept
{
    const char *text = std::getenv("SGL_KERNEL_NPU_LOG_LEVEL");
    Level parsed = Level::WARN;
    if (ParseLevel(text, parsed)) {
        return static_cast<int>(parsed);
    }
    return kDefaultLevel;
}

inline bool IsEnabled(Level level) noexcept
{
    return g_level.load(std::memory_order_relaxed) >= static_cast<int>(level);
}

// Runtime configuration API.
inline void SetLevel(Level level) noexcept
{
    const int value = static_cast<int>(level);
    if (value < static_cast<int>(Level::ERROR) || value > static_cast<int>(Level::DEBUG)) {
        g_level.store(kDefaultLevel, std::memory_order_relaxed);
        return;
    }
    g_level.store(value, std::memory_order_relaxed);
}

inline bool SetLevel(const char *level_name) noexcept
{
    Level parsed = Level::WARN;
    if (!ParseLevel(level_name, parsed)) {
        return false;
    }
    SetLevel(parsed);
    return true;
}

inline Level GetLevel() noexcept
{
    return static_cast<Level>(g_level.load(std::memory_order_relaxed));
}

inline Level GetMinimumLevel() noexcept
{
    return GetLevel();
}

namespace detail {

inline const char *BaseName(const char *path) noexcept
{
    if (path == nullptr) {
        return "?";
    }
    const char *base = path;
    for (const char *p = path; *p != '\0'; ++p) {
        if (*p == '/' || *p == '\\') {
            base = p + 1;
        }
    }
    return base;
}

inline long CurrentTid() noexcept
{
#if defined(__linux__)
    return static_cast<long>(::syscall(SYS_gettid));
#elif defined(__APPLE__)
    uint64_t tid = 0;
    pthread_threadid_np(nullptr, &tid);
    return static_cast<long>(tid);
#else
    return 0;
#endif
}

inline long CurrentPid() noexcept
{
#if defined(__unix__) || defined(__APPLE__)
    return static_cast<long>(::getpid());
#else
    return 0;
#endif
}

inline void WriteAll(int fd, const char *data, size_t len) noexcept
{
#if defined(__unix__) || defined(__APPLE__)
    size_t written = 0;
    while (written < len) {
        const ssize_t rc = ::write(fd, data + written, len - written);
        if (rc > 0) {
            written += static_cast<size_t>(rc);
            continue;
        }
        if (rc < 0 && errno == EINTR) {
            continue;
        }
        break;
    }
#else
    (void)fd;
    (void)data;
    (void)len;
#endif
}

// Writes to a console descriptor (which may be a pipe or socket) without
// letting a closed reader deliver SIGPIPE to the whole process. Only catches a
// SIGPIPE raised while this call has it blocked.
inline void WriteAllNoSigpipe(int fd, const char *data, size_t len) noexcept
{
#if defined(__unix__) || defined(__APPLE__)
    sigset_t pipe_mask;
    sigset_t old_mask;
    sigemptyset(&pipe_mask);
    sigaddset(&pipe_mask, SIGPIPE);
    const bool masked = ::pthread_sigmask(SIG_BLOCK, &pipe_mask, &old_mask) == 0;
    bool pipe_was_pending = false;
    if (masked) {
        sigset_t pending;
        if (::sigpending(&pending) == 0) {
            pipe_was_pending = ::sigismember(&pending, SIGPIPE) == 1;
        }
    }
    WriteAll(fd, data, len);
    if (masked) {
        if (!pipe_was_pending) {
            sigset_t pending;
            if (::sigpending(&pending) == 0 && ::sigismember(&pending, SIGPIPE) == 1) {
                int sig = 0;
                (void)::sigwait(&pipe_mask, &sig);
            }
        }
        (void)::pthread_sigmask(SIG_SETMASK, &old_mask, nullptr);
    }
#else
    (void)fd;
    (void)data;
    (void)len;
#endif
}

// Process-wide sink. Intentionally allocated with `new` and never destroyed so
// that logging during late static teardown cannot touch a destroyed mutex.
class Sink
{
public:
    Sink() noexcept
    {
        SyncConfigFlags();
    }

    void Write(const char *record, size_t len) noexcept
    {
        // Console output has its own mutex so a slow/blocking stderr reader
        // cannot stall file writers (and vice versa).
        if (console_enabled_.load(std::memory_order_relaxed)) {
            std::lock_guard<std::mutex> console_lock(*console_mutex_);
            WriteConsole(record, len);
        }
        if (!file_enabled_.load(std::memory_order_relaxed)) {
            return;
        }
        std::lock_guard<std::mutex> file_lock(*file_mutex_);
        if (g_config.file_path[0] != '\0') {
            WriteFile(record, len);
        }
    }

    void Flush() noexcept
    {
        std::lock_guard<std::mutex> file_lock(*file_mutex_);
#if defined(__unix__) || defined(__APPLE__)
        if (log_fd_ >= 0) {
            (void)::fsync(log_fd_);
        }
#endif
    }

    // Atomically replaces the runtime configuration and closes any open file
    // handle so the new configuration takes effect on the next record.
    void ApplyConfig(const RuntimeConfig &cfg) noexcept
    {
        std::lock_guard<std::mutex> file_lock(*file_mutex_);
        CloseLogFile();
        CloseLockFile();
        g_config = cfg;
        console_enabled_.store(cfg.console, std::memory_order_relaxed);
        file_enabled_.store(cfg.file_path[0] != '\0', std::memory_order_relaxed);
    }

    // Called by the environment bootstrap in case a record from another
    // translation unit's static constructor created the sink before
    // g_env_initialized ran.
    void SyncConfigFlags() noexcept
    {
        console_enabled_.store(g_config.console, std::memory_order_relaxed);
        file_enabled_.store(g_config.file_path[0] != '\0', std::memory_order_relaxed);
    }

    // Called in a forked child. The child has only one thread, so a mutex that
    // was held by another parent thread would deadlock forever; replace both
    // mutex objects. Inherited descriptors share open file descriptions with
    // the parent (notably flock locks), so close them and let the next write
    // reopen fresh descriptors. The old mutex objects are intentionally leaked:
    // destroying a mutex that may have been locked at fork time is undefined.
    void ResetAfterFork() noexcept
    {
        CloseLogFile();
        CloseLockFile();
        current_size_ = 0;
        file_mutex_ = new std::mutex();
        console_mutex_ = new std::mutex();
    }

private:
    static constexpr int kInvalidFd = -1;

    void WriteConsole(const char *record, size_t len) noexcept
    {
#if defined(__unix__) || defined(__APPLE__)
        WriteAllNoSigpipe(STDERR_FILENO, record, len);
#else
        std::fwrite(record, 1, len, stderr);
        std::fflush(stderr);
#endif
    }

    void CloseLogFile() noexcept
    {
#if defined(__unix__) || defined(__APPLE__)
        if (log_fd_ >= 0) {
            ::close(log_fd_);
            log_fd_ = kInvalidFd;
        }
#endif
        current_size_ = 0;
    }

    void CloseLockFile() noexcept
    {
#if defined(__unix__) || defined(__APPLE__)
        if (lock_fd_ >= 0) {
            ::close(lock_fd_);
            lock_fd_ = kInvalidFd;
        }
#endif
        lock_opened_path_[0] = '\0';
    }

#if defined(__unix__) || defined(__APPLE__)
    static int OpenAppend(const char *path) noexcept
    {
        return ::open(path, O_WRONLY | O_APPEND | O_CREAT | O_CLOEXEC | kNoFollowOpenFlag, 0644);
    }

    bool EnsureLockFile(const char *path) noexcept
    {
        if (std::strcmp(lock_opened_path_, path) == 0 && lock_fd_ >= 0) {
            return true;
        }
        if (lock_fd_ >= 0) {
            CloseLockFile();
        }
        char lock_path[kMaxPathLength + 16];
        const int n = std::snprintf(lock_path, sizeof(lock_path), "%s.lock", path);
        if (n <= 0 || static_cast<size_t>(n) >= sizeof(lock_path)) {
            return false;
        }
        lock_fd_ = ::open(lock_path, O_RDWR | O_CREAT | O_CLOEXEC | kNoFollowOpenFlag, 0644);
        if (lock_fd_ < 0) {
            return false;
        }
        if (std::strlen(path) < sizeof(lock_opened_path_)) {
            std::memcpy(lock_opened_path_, path, std::strlen(path) + 1);
        }
        return true;
    }

    // Caller holds flock on lock_fd_ (when available).
    bool EnsureLogFile(const char *path) noexcept
    {
        if (log_fd_ >= 0) {
            struct stat fd_stat;
            struct stat path_stat;
            if (::fstat(log_fd_, &fd_stat) == 0 && ::stat(path, &path_stat) == 0 &&
                fd_stat.st_dev == path_stat.st_dev && fd_stat.st_ino == path_stat.st_ino) {
                return true;
            }
            // Another process rotated or removed the file: reopen the active path.
            CloseLogFile();
        }
        log_fd_ = OpenAppend(path);
        if (log_fd_ < 0) {
            return false;
        }
        struct stat st;
        current_size_ = (::fstat(log_fd_, &st) == 0 && st.st_size > 0) ? static_cast<unsigned long long>(st.st_size)
                                                                         : 0ULL;
        return true;
    }

    void Rotate(const char *path) noexcept
    {
        CloseLogFile();
        if (g_config.max_files <= 1) {
            (void)::unlink(path);
        } else {
            char old_name[kMaxPathLength + 32];
            char new_name[kMaxPathLength + 32];
            (void)std::snprintf(old_name, sizeof(old_name), "%s.%d", path, g_config.max_files - 1);
            (void)::unlink(old_name);
            for (int i = g_config.max_files - 1; i >= 2; --i) {
                (void)std::snprintf(old_name, sizeof(old_name), "%s.%d", path, i - 1);
                (void)std::snprintf(new_name, sizeof(new_name), "%s.%d", path, i);
                (void)::rename(old_name, new_name);
            }
            (void)std::snprintf(new_name, sizeof(new_name), "%s.1", path);
            (void)::rename(path, new_name);
        }
        // Reopen: creates a fresh active file.
        log_fd_ = OpenAppend(path);
        current_size_ = 0;
    }

    void WriteFile(const char *record, size_t len) noexcept
    {
        const char *path = g_config.file_path;
        const bool have_lock_file = EnsureLockFile(path);
        if (have_lock_file && ::flock(lock_fd_, LOCK_EX) != 0) {
            // Best effort: continue without the cross-process lock rather than
            // dropping the record.
        }
        if (EnsureLogFile(path)) {
            // Refresh the size from the descriptor: other processes may have
            // appended since our last write, so the cached counter alone is
            // not a safe rotation trigger.
            struct stat st;
            if (::fstat(log_fd_, &st) == 0) {
                current_size_ = st.st_size > 0 ? static_cast<unsigned long long>(st.st_size) : 0ULL;
            }
            if (g_config.max_bytes > 0 && current_size_ > 0 &&
                current_size_ + static_cast<unsigned long long>(len) > g_config.max_bytes) {
                Rotate(path);
            }
            if (log_fd_ >= 0) {
                WriteAll(log_fd_, record, len);
                current_size_ += static_cast<unsigned long long>(len);
            }
        }
        if (have_lock_file) {
            (void)::flock(lock_fd_, LOCK_UN);
        }
    }
#endif

    std::atomic<bool> console_enabled_{true};
    std::atomic<bool> file_enabled_{false};
    std::mutex *file_mutex_ = new std::mutex();
    std::mutex *console_mutex_ = new std::mutex();
    int log_fd_ = kInvalidFd;
    int lock_fd_ = kInvalidFd;
    unsigned long long current_size_ = 0;
    char lock_opened_path_[kMaxPathLength] = {0};
};

inline std::atomic<Sink *> g_sink_instance{nullptr};

inline void SinkAtForkChild() noexcept
{
    Sink *sink = g_sink_instance.load(std::memory_order_acquire);
    if (sink != nullptr) {
        sink->ResetAfterFork();
    }
}

inline Sink &GetSink() noexcept
{
    static Sink *sink = []() noexcept -> Sink * {
        Sink *created = new Sink();
        g_sink_instance.store(created, std::memory_order_release);
#if defined(__unix__) || defined(__APPLE__)
        (void)::pthread_atfork(nullptr, nullptr, &SinkAtForkChild);
#endif
        return created;
    }();
    return *sink;
}

inline void FormatTimestamp(char *out, size_t out_size) noexcept
{
    struct timespec ts;
    ts.tv_sec = 0;
    ts.tv_nsec = 0;
#if defined(__unix__) || defined(__APPLE__)
    (void)::clock_gettime(CLOCK_REALTIME, &ts);
#else
    ts.tv_sec = static_cast<time_t>(std::time(nullptr));
#endif
    // Cache the second-resolution prefix per thread: localtime_r is the most
    // expensive part of the enabled path and only changes once per second.
    thread_local time_t cached_sec = static_cast<time_t>(-1);
    thread_local char cached_prefix[80] = {0};
    if (ts.tv_sec != cached_sec) {
        struct tm tm_buf;
        std::memset(&tm_buf, 0, sizeof(tm_buf));
#if defined(__unix__) || defined(__APPLE__)
        (void)::localtime_r(&ts.tv_sec, &tm_buf);
#else
        (void)::localtime_s(&tm_buf, &ts.tv_sec);
#endif
        (void)std::snprintf(cached_prefix, sizeof(cached_prefix), "%04d-%02d-%02d %02d:%02d:%02d", tm_buf.tm_year + 1900,
                            tm_buf.tm_mon + 1, tm_buf.tm_mday, tm_buf.tm_hour, tm_buf.tm_min, tm_buf.tm_sec);
        cached_sec = ts.tv_sec;
    }
    const long millis = static_cast<long>((ts.tv_nsec / 1000000L) % 1000L);
    (void)std::snprintf(out, out_size, "%s.%03ld", cached_prefix, millis);
}

}  // namespace detail

// Runs before main / at shared-library load. Inline variables have one
// instance per shared object in C++17. Defined after Sink so that a sink
// created by an early static-constructor log can be brought in sync with the
// environment configuration.
[[maybe_unused]] inline const bool g_env_initialized = []() noexcept {
    LoadEnv(g_config);
    g_level.store(ParseEnvLevel(), std::memory_order_relaxed);
    detail::Sink *sink = detail::g_sink_instance.load(std::memory_order_acquire);
    if (sink != nullptr) {
        sink->SyncConfigFlags();
    }
    return true;
}();

// Core emit entry point. Safe to call directly but prefer the SGL_LOG_* macros
// so that disabled levels skip argument evaluation entirely.
#if defined(__GNUC__) || defined(__clang__)
__attribute__((format(printf, 4, 5)))
#endif
inline void LogMessage(Level level, const char *file, int line, const char *fmt, ...) noexcept
{
    if (!IsEnabled(level)) {
        return;
    }
    va_list args;
    va_start(args, fmt);
    char message[kMaxMessageSize];
    message[0] = '\0';
    if (fmt != nullptr) {
        const int written = std::vsnprintf(message, sizeof(message), fmt, args);
        if (written < 0) {
            message[0] = '\0';
        } else if (static_cast<size_t>(written) >= sizeof(message)) {
            // vsnprintf truncated the message and NUL-terminated it.
            message[sizeof(message) - 1] = '\0';
        }
    }
    va_end(args);

    char timestamp[128];
    detail::FormatTimestamp(timestamp, sizeof(timestamp));

    char record[kMaxRecordSize];
    const int record_len = std::snprintf(record, sizeof(record), "[%s] [%s] [pid=%ld tid=%ld] [%s:%d] %s\n", timestamp,
                                         LevelName(level), detail::CurrentPid(), detail::CurrentTid(),
                                         detail::BaseName(file), line, message);
    if (record_len <= 0) {
        return;
    }
    size_t len = static_cast<size_t>(record_len);
    if (len >= sizeof(record)) {
        // Truncated by snprintf; make sure the record is still newline-terminated.
        record[sizeof(record) - 2] = '\n';
        record[sizeof(record) - 1] = '\0';
        len = sizeof(record) - 1;
    }
    detail::GetSink().Write(record, len);
}

// Re-reads all SGL_KERNEL_NPU_LOG_* environment variables and resets the level.
// Primarily useful for tests and for embedding processes that reconfigure
// logging at runtime. Thread-safe with respect to concurrent log calls.
inline void ReloadFromEnv() noexcept
{
    RuntimeConfig cfg;
    LoadEnv(cfg);
    const int env_level = ParseEnvLevel();
    detail::GetSink().ApplyConfig(cfg);
    g_level.store(env_level, std::memory_order_relaxed);
}

inline void Flush() noexcept
{
    detail::GetSink().Flush();
}

}  // namespace logging
}  // namespace sglang

// Define SGL_LOG_DISABLE at compile time to compile all SGL_LOG_* statements
// out completely (e.g. for release builds of hot paths). Runtime IsEnabled()
// and the C++ API remain available.
#ifdef SGL_LOG_DISABLE
#define SGL_LOG_IMPL(level_value, ...) \
    do {                               \
    } while (false)
#else
#define SGL_LOG_IMPL(level_value, ...)                                                                   \
    do {                                                                                                 \
        if (::sglang::logging::IsEnabled(level_value)) {                                                 \
            ::sglang::logging::LogMessage((level_value), __FILE__, __LINE__, __VA_ARGS__);               \
        }                                                                                                \
    } while (false)
#endif

#define SGL_LOG_ERROR(...) SGL_LOG_IMPL(::sglang::logging::Level::ERROR, __VA_ARGS__)
#define SGL_LOG_WARN(...) SGL_LOG_IMPL(::sglang::logging::Level::WARN, __VA_ARGS__)
#define SGL_LOG_INFO(...) SGL_LOG_IMPL(::sglang::logging::Level::INFO, __VA_ARGS__)
#define SGL_LOG_DEBUG(...) SGL_LOG_IMPL(::sglang::logging::Level::DEBUG, __VA_ARGS__)

#endif  // SGL_KERNEL_NPU_SGL_LOG_H
