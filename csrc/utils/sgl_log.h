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
//      paths taken while a device failure is being reported. Rotation is
//      serialized across processes with an advisory lock on a sidecar
//      <path>.lock file, and every write re-checks that its handle still
//      points at the active path, so a rank that loses a rotation race
//      reopens the fresh file instead of writing into a renamed segment.
//
// Environment variables (all read lazily once, at the first log call):
//   SGL_KERNEL_NPU_LOG_LEVEL      ERROR | WARN | INFO | DEBUG   (default: WARN)
//   SGL_KERNEL_NPU_LOG_FILE       path to the log file          (default: empty = no file)
//   SGL_KERNEL_NPU_LOG_TO_CONSOLE 1 | 0, stderr console output  (default: 1; any value
//                                 other than the literal "0" (including "false"
//                                 or "off") is treated as enabled)
//   SGL_KERNEL_NPU_LOG_MAX_SIZE_MB  max size of one file in MiB (default: 16; clamped
//                                 to a safe upper bound to avoid overflow)
//   SGL_KERNEL_NPU_LOG_MAX_FILES    rotated segments kept besides the active file
//                                 (default: 3, clamped to 256; a full set keeps
//                                 MAX_FILES + 1 files on disk: the active file
//                                 plus N rotated segments)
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
//     call, so callers may pass expensive expressions safely). Enabled sites
//     evaluate their arguments eagerly; guard log-only expressions yourself
//     if they can throw on malformed inputs.
//   - Formatting uses snprintf-style variadics into a fixed stack buffer;
//     messages are truncated, never allocated.
//   - File writes use a single write(2) per record with O_APPEND, which is
//     atomic-enough for line-oriented logs across processes on local
//     filesystems. Rotation is serialized across processes with an advisory
//     lock; a process whose handle was rotated away detects the inode change
//     on its next write and reopens the active file. The rotation decision
//     reads the file's real size (fstat) while holding the lock, so records
//     appended by other ranks count toward the threshold. If the lock file
//     cannot be opened or locked, the record goes to the console only and
//     the shared sink is skipped rather than written unprotected.
//   - No C++ exceptions are used anywhere; only POSIX/stdio C calls. The emit
//     path is noexcept and silently degrades to "no output" if the file cannot
//     be opened. After an unrecoverable file IO error the file sink latches
//     itself off for the rest of the process (console output is unaffected),
//     so a broken path costs at most one failed open, not one per record.
//   - The config and sink singletons are intentionally never destroyed
//     (leaky by design), so logging stays safe from other translation units'
//     static destructors during process exit.

#pragma once

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <limits>
#include <mutex>
#include <new>
#include <string>

#include <fcntl.h>
#include <sys/file.h>  // flock: exclusive cross-process lock, valid on any open fd
#include <sys/stat.h>
#include <unistd.h>

namespace sgl_kernel_npu {
namespace log {

enum Level : int { LEVEL_ERROR = 0, LEVEL_WARN = 1, LEVEL_INFO = 2, LEVEL_DEBUG = 3 };

namespace detail {

// One-time environment parsing. Function-local static variables give thread-safe lazy
// initialization; after that, `enabled()` only does a relaxed atomic load.
struct Config {
    std::atomic<int> level{LEVEL_WARN};
    std::atomic<bool> console{true};
    // File state is guarded by mutex, atomics only for the fast-path checks.
    std::atomic<bool> file_enabled{false};
    std::string file_path;
    long max_size_bytes = 16L * 1024L * 1024L;
    int max_files = 3;
    // Retention cap: rotation renames every existing segment, so absurdly large
    // retention values would turn each rotation into millions of rename calls
    // while holding the cross-process lock. 256 segments is far above any
    // realistic retention need.
    static constexpr long kMaxFiles = 256;

    static int parse_level(const char *s)
    {
        if (!s) return LEVEL_WARN;
        if (std::strcmp(s, "ERROR") == 0) return LEVEL_ERROR;
        if (std::strcmp(s, "WARN") == 0) return LEVEL_WARN;
        if (std::strcmp(s, "INFO") == 0) return LEVEL_INFO;
        if (std::strcmp(s, "DEBUG") == 0) return LEVEL_DEBUG;
        return LEVEL_WARN;
    }

    // Parses a positive long, clamped to `upper`. The complete numeric input is
    // validated with strtoll: the whole string must be consumed (trailing
    // garbage like "16abc" is rejected) and out-of-range values are detected via
    // errno rather than relying on the unspecified saturation of atol. Callers
    // pass bounds that keep the subsequent arithmetic (MiB scaling, int
    // narrowing) inside range.
    static long parse_long(const char *s, long def, long upper)
    {
        if (!s || !*s) return def;
        errno = 0;
        char *end = nullptr;
        long long v = std::strtoll(s, &end, 10);
        if (errno == ERANGE || end == s || (end != nullptr && *end != '\0')) return def;
        if (v <= 0) return def;
        // Clamp before narrowing so the cast is safe even where long is 32-bit.
        if (v > upper) return upper;
        return static_cast<long>(v);
    }

    void load_from_env()
    {
        level.store(parse_level(std::getenv("SGL_KERNEL_NPU_LOG_LEVEL")), std::memory_order_relaxed);
        const char *c = std::getenv("SGL_KERNEL_NPU_LOG_TO_CONSOLE");
        console.store(!(c && std::strcmp(c, "0") == 0), std::memory_order_relaxed);
        const char *f = std::getenv("SGL_KERNEL_NPU_LOG_FILE");
        if (f && *f) {
            file_path = f;
            const long kMaxMiB = std::numeric_limits<long>::max() / (1024L * 1024L);
            max_size_bytes = parse_long(std::getenv("SGL_KERNEL_NPU_LOG_MAX_SIZE_MB"), 16, kMaxMiB) * 1024L * 1024L;
            max_files = static_cast<int>(parse_long(std::getenv("SGL_KERNEL_NPU_LOG_MAX_FILES"), 3, kMaxFiles));
            file_enabled.store(true, std::memory_order_relaxed);
        }
    }
};

inline Config &config()
{
    // Leaky singleton: never destroyed, so logging remains safe from static
    // destructors of other translation units during process exit.
    static Config *cfg = []() {
        // nothrow so a first-call allocation failure cannot escape the macro.
        Config *c = new (std::nothrow) Config();
        if (c != nullptr) {
            try {
                c->load_from_env();
            } catch (...) {
                // Env parsing never throws on its own; this guard only covers an
                // allocation failure, after which the remaining defaults stay in
                // place and logging must not throw out of the first call.
            }
            return c;
        }
        // Allocation failure while an OOM/error path is being reported: fall
        // back to a non-allocating default state (WARN level, console only, no
        // file) instead of letting std::bad_alloc mask the original error.
        // Placement-new into aligned static storage so this fallback, like the
        // heap singletons above, is never destroyed (leaky by design).
        alignas(Config) static unsigned char fallback_storage[sizeof(Config)];
        static Config *fallback = new (fallback_storage) Config();
        return fallback;
    }();
    return *cfg;
}

inline const char *level_name(int lv)
{
    switch (lv) {
        case LEVEL_ERROR:
            return "ERROR";
        case LEVEL_WARN:
            return "WARN";
        case LEVEL_INFO:
            return "INFO";
        default:
            return "DEBUG";
    }
}

// RAII wrapper for the cross-process lock file: the lock (and its fd) is
// released on every exit path, including the early returns taken when a
// (re)open fails, so a failure can never leave the log file locked; a stuck
// lock would hang this process and every other rank writing the same file.
struct ProcessLock {
    int fd;
    bool valid;  // true only when the lock file was opened AND locked
    explicit ProcessLock(const std::string &lock_path)
        : fd(open(lock_path.c_str(), O_RDWR | O_CREAT, 0600)), valid(false)
    {
        // O_RDWR: flock(LOCK_EX) is an exclusive lock valid on any open fd, and
        // open with O_CREAT bootstraps the lock file (no separate fallback). A
        // blocking flock interrupted by a signal (EINTR) retries and keeps
        // waiting; any other open or flock failure leaves valid == false:
        // without mutual exclusion another rank may be renaming the shared
        // file, so the caller must skip the shared sink instead of writing
        // into it unprotected.
        if (fd >= 0) {
            int rc;
            do {
                rc = flock(fd, LOCK_EX);
            } while (rc != 0 && errno == EINTR);
            valid = (rc == 0);
        }
    }
    bool holds_lock() const
    {
        return valid;
    }
    ~ProcessLock()
    {
        if (fd >= 0) {
            flock(fd, LOCK_UN);
            close(fd);
        }
    }
    ProcessLock(const ProcessLock &) = delete;
    ProcessLock &operator=(const ProcessLock &) = delete;
};

// C-only file sink: open/append/rotate with POSIX calls, no exceptions.
struct FileSink {
    std::mutex mu;
    FILE *fp = nullptr;
    long written = 0;
    // Latched after an unrecoverable IO error: the file sink stays disabled for
    // the rest of the process so a broken path costs one failed open, not one
    // per record. Console output is unaffected.
    std::atomic<bool> failed{false};

    static long file_size(FILE *f)
    {
        if (!f) return 0;
        long cur = std::ftell(f);
        std::fseek(f, 0, SEEK_END);
        long end = std::ftell(f);
        std::fseek(f, cur, SEEK_SET);
        return end;
    }

    // True when `fp` still points at the file currently named `path`. After
    // another process rotates the file, our handle refers to a renamed segment
    // and this returns false.
    bool handle_matches_path(const std::string &path)
    {
        if (!fp) return false;
        struct stat fst;
        if (fstat(fileno(fp), &fst) != 0) return true;  // cannot tell; keep writing
        struct stat pst;
        if (stat(path.c_str(), &pst) != 0) return false;  // active file gone: reopen fresh
        return fst.st_dev == pst.st_dev && fst.st_ino == pst.st_ino;
    }

    // Rotates name -> name.1 -> ... -> name.N (oldest dropped). Returns true
    // only when the active file itself was renamed away. Caller must hold the
    // cross-process lock (see write()): writes and rotation are fully
    // serialized so no rank can keep appending into a segment about to be
    // renamed or overwritten.
    static bool rotate_files(const std::string &path, int max_files)
    {
        if (max_files < 1) max_files = 1;
        std::string old = path + "." + std::to_string(max_files);
        std::remove(old.c_str());
        for (int i = max_files - 1; i >= 1; --i) {
            std::string src = path + "." + std::to_string(i);
            std::string dst = path + "." + std::to_string(i + 1);
            // A missing segment is fine (fewer than the cap so far); any other
            // failure means the shift did not happen as planned.
            if (std::rename(src.c_str(), dst.c_str()) != 0 && errno != ENOENT) return false;
        }
        return std::rename(path.c_str(), (path + ".1").c_str()) == 0;
    }

    void write(const char *msg, size_t len, const std::string &path, long max_bytes, int max_files)
    {
        if (failed.load(std::memory_order_relaxed)) return;
        std::lock_guard<std::mutex> guard(mu);
        if (failed.load(std::memory_order_relaxed)) return;
        // Cross-process serialization: writes, stale-handle reopen and rotation
        // all run under an advisory lock on <path>.lock, so concurrent ranks can
        // never append into a segment being renamed away or overwrite an active
        // segment. The held region is a handful of syscalls, which bounds any
        // wait; the RAII ProcessLock releases it on every exit path.
        ProcessLock lock(path + ".lock");
        if (!lock.holds_lock()) {
            // No mutual exclusion: another rank could be renaming the shared file
            // right now, and appending into it blind risks stranding records in a
            // renamed segment. Skip the shared sink for this record — the console
            // copy has already been emitted by the caller.
            return;
        }
        if (!fp) {
            fp = std::fopen(path.c_str(), "a");
            if (!fp) {
                // Broken path: latch off so it costs one failed open per process, not
                // one per record; console output is unaffected.
                failed.store(true, std::memory_order_relaxed);
                return;
            }
            written = file_size(fp);
        } else if (!handle_matches_path(path)) {
            // Another process rotated the active file under us: drop the stale
            // handle (data already flushed per record) and reopen the fresh file,
            // so we never append into a renamed segment or re-rotate the same
            // numbered files behind the rank that won.
            std::fclose(fp);
            fp = nullptr;
            fp = std::fopen(path.c_str(), "a");
            if (!fp) {
                failed.store(true, std::memory_order_relaxed);
                return;
            }
            written = file_size(fp);
        }
        // Refresh the cached size from the file itself before deciding to
        // rotate: another rank may have appended between our records without
        // rotating (its bytes land on the same inode), so a cached counter
        // could let one record slip past the threshold.
        struct stat pst;
        if (fstat(fileno(fp), &pst) == 0 && pst.st_size >= 0) {
            written = static_cast<long>(pst.st_size);
        }
        if (written + static_cast<long>(len) > max_bytes) {
            // Flush before renaming: fclose may leave buffered data behind, and
            // renaming first would strand it in the renamed segment.
            if (std::fflush(fp) != 0) {
                std::fclose(fp);
                fp = nullptr;
                written = 0;
                failed.store(true, std::memory_order_relaxed);
                return;
            }
            // Buffered data was flushed above, so renaming is still safe even if
            // the close reports an error. Clear `fp` unconditionally: the rotate
            // path builds std::string arguments that may throw, and a dangling
            // closed handle must never survive to the next call.
            std::fclose(fp);
            fp = nullptr;
            const bool rotated = rotate_files(path, max_files);
            fp = std::fopen(path.c_str(), "a");
            if (!fp) {
                failed.store(true, std::memory_order_relaxed);
                return;
            }
            if (rotated) {
                written = 0;
            } else {
                // Rotation was refused (e.g. the rename failed): keep appending to
                // the still-present active file with a truthful size so the next
                // record retries the decision instead of trusting a phantom reset.
                struct stat rst;
                written =
                    (fstat(fileno(fp), &rst) == 0 && rst.st_size >= 0) ? static_cast<long>(rst.st_size) : file_size(fp);
            }
        }
        size_t n = std::fwrite(msg, 1, len, fp);
        if (n == len && std::fflush(fp) == 0) {
            // Record fully handed to the OS only after a successful flush.
            // ftell (not a local counter) is the real file size: with several ranks
            // appending through their own handles, a per-process counter would
            // undercount and suppress rotation long past the size threshold.
            long cur = std::ftell(fp);
            written = cur > 0 ? cur : written + static_cast<long>(len);
        } else {
            // Disk full or IO error: latch the file sink off to avoid spinning on
            // a broken path (see the header note for the latch rationale).
            std::fclose(fp);
            fp = nullptr;
            written = 0;
            failed.store(true, std::memory_order_relaxed);
        }
    }
};

inline FileSink &sink()
{
    // Leaky singleton, same rationale as config(): never destroyed so late
    // destructors can still log.
    static FileSink *s = new FileSink();
    return *s;
}

// Formats "LEVEL timestamp [file:line] message\n" into a fixed stack buffer.
// Returns the number of bytes written to buf. Never allocates, never throws.
inline int format_record(char *buf, size_t cap, int lv, const char *file, int line, const char *fmt, va_list args)
{
    std::chrono::system_clock::duration d = std::chrono::system_clock::now().time_since_epoch();
    long long ms = std::chrono::duration_cast<std::chrono::milliseconds>(d).count();
    if (ms < 0) ms = 0;  // clock set before the epoch: clamp, keep %03d non-negative
    time_t sec = static_cast<time_t>(ms / 1000);
    int frac = static_cast<int>(ms % 1000);
    struct tm tmv;
    const bool have_time = localtime_r(&sec, &tmv) != nullptr;
    // Keep the file name only, paths are noisy in logs.
    const char *base = std::strrchr(file, '/');
    base = base ? base + 1 : file;
    char msg[1024];
    int msg_len = std::vsnprintf(msg, sizeof(msg), fmt, args);
    if (msg_len < 0) msg_len = 0;
    if (static_cast<size_t>(msg_len) >= sizeof(msg)) msg_len = sizeof(msg) - 1;
    int n;
    if (have_time) {
        n = std::snprintf(buf, cap, "%02d-%02d %02d:%02d:%02d.%03d %s [%s:%d] %.*s\n", tmv.tm_mon + 1, tmv.tm_mday,
                          tmv.tm_hour, tmv.tm_min, tmv.tm_sec, frac, level_name(lv), base, line, msg_len, msg);
    } else {
        n = std::snprintf(buf, cap, "--.-- --:--:--.%03d %s [%s:%d] %.*s\n", frac, level_name(lv), base, line, msg_len,
                          msg);
    }
    if (n < 0) return 0;
    if (static_cast<size_t>(n) >= cap) n = static_cast<int>(cap) - 1;
    return n;
}

}  // namespace detail

// Fast-path level check. One relaxed atomic load; inline-able to a compare.
inline bool enabled(int lv)
{
    return detail::config().level.load(std::memory_order_relaxed) >= lv;
}

// Runtime level adjustment for hosts that want to raise verbosity on demand
// (e.g. from a debug entry point). Thread-safe.
inline void set_level(int lv)
{
    detail::config().level.store(lv, std::memory_order_relaxed);
}

// Emit a record. Never throws; console and file failures are silent.
inline void emit(int lv, const char *file, int line, const char *fmt, ...)
{
    char buf[1536];
    va_list args;
    va_start(args, fmt);
    int n = detail::format_record(buf, sizeof(buf), lv, file, line, fmt, args);
    va_end(args);
    if (n <= 0) return;
    try {
        detail::Config &cfg = detail::config();
        if (cfg.console.load(std::memory_order_relaxed)) {
            std::fwrite(buf, 1, static_cast<size_t>(n), stderr);
            // Best-effort flush to keep records ordered with the file sink; stderr
            // failures have nowhere better to go and are deliberately ignored.
            (void)std::fflush(stderr);
        }
        if (cfg.file_enabled.load(std::memory_order_relaxed)) {
            detail::sink().write(buf, static_cast<size_t>(n), cfg.file_path, cfg.max_size_bytes, cfg.max_files);
        }
    } catch (...) {
        // Logging must never throw, including on device-error paths.
    }
}

}  // namespace log
}  // namespace sgl_kernel_npu

// Public macros. The `enabled()` check keeps disabled sites at the cost of a
// single branch; the variadic arguments of a disabled site are not evaluated.
#define SGL_LOG_ERROR(...)                                                                                    \
    do {                                                                                                      \
        if (::sgl_kernel_npu::log::enabled(::sgl_kernel_npu::log::LEVEL_ERROR))                               \
            ::sgl_kernel_npu::log::emit(::sgl_kernel_npu::log::LEVEL_ERROR, __FILE__, __LINE__, __VA_ARGS__); \
    } while (0)
#define SGL_LOG_WARN(...)                                                                                    \
    do {                                                                                                     \
        if (::sgl_kernel_npu::log::enabled(::sgl_kernel_npu::log::LEVEL_WARN))                               \
            ::sgl_kernel_npu::log::emit(::sgl_kernel_npu::log::LEVEL_WARN, __FILE__, __LINE__, __VA_ARGS__); \
    } while (0)
#define SGL_LOG_INFO(...)                                                                                    \
    do {                                                                                                     \
        if (::sgl_kernel_npu::log::enabled(::sgl_kernel_npu::log::LEVEL_INFO))                               \
            ::sgl_kernel_npu::log::emit(::sgl_kernel_npu::log::LEVEL_INFO, __FILE__, __LINE__, __VA_ARGS__); \
    } while (0)
#define SGL_LOG_DEBUG(...)                                                                                    \
    do {                                                                                                      \
        if (::sgl_kernel_npu::log::enabled(::sgl_kernel_npu::log::LEVEL_DEBUG))                               \
            ::sgl_kernel_npu::log::emit(::sgl_kernel_npu::log::LEVEL_DEBUG, __FILE__, __LINE__, __VA_ARGS__); \
    } while (0)
