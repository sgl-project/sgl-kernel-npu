// Licensed under the BSD 3-Clause License.
#include "sgl_kernel_npu/logging.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <mutex>
#include <thread>

#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#define SGL_LOG_POSIX 1
#else
#define SGL_LOG_POSIX 0
#endif

namespace sgl_kernel_npu {
namespace logging {
namespace {

struct Config {
    Level level = Level::kWarn;
    std::string file;
    bool console = true;
    uint64_t max_bytes = 10ull * 1024 * 1024;
    int max_files = 3;
};

std::mutex& Mu() {
    static std::mutex m;
    return m;
}

Config& Cfg() {
    static Config c;
    return c;
}

std::atomic<bool>& Initialized() noexcept {
    static std::atomic<bool> v{false};
    return v;
}

Level ParseLevel(const char* s) noexcept {
    if (s == nullptr) return Level::kWarn;
    if (std::strcmp(s, "OFF") == 0) return Level::kOff;
    if (std::strcmp(s, "ERROR") == 0) return Level::kError;
    if (std::strcmp(s, "WARN") == 0) return Level::kWarn;
    if (std::strcmp(s, "INFO") == 0) return Level::kInfo;
    if (std::strcmp(s, "DEBUG") == 0) return Level::kDebug;
    return Level::kWarn;  // unknown value: fall back to default, never crash
}

uint64_t ParseU64(const char* s, uint64_t fallback) noexcept {
    if (s == nullptr || *s == '\0') return fallback;
    char* end = nullptr;
    unsigned long long v = std::strtoull(s, &end, 10);
    if (end == s) return fallback;
    return static_cast<uint64_t>(v);
}

const char* LevelName(Level l) noexcept {
    switch (l) {
        case Level::kError: return "ERROR";
        case Level::kWarn: return "WARN";
        case Level::kInfo: return "INFO";
        case Level::kDebug: return "DEBUG";
        default: return "OFF";
    }
}

void LoadLocked() {  // may allocate; callers catch
    Config c;
    c.level = ParseLevel(std::getenv("SGL_KERNEL_NPU_LOG_LEVEL"));
    const char* f = std::getenv("SGL_KERNEL_NPU_LOG_FILE");
    c.file = (f != nullptr) ? f : "";
    const char* con = std::getenv("SGL_KERNEL_NPU_LOG_CONSOLE");
    c.console = !(con != nullptr && std::strcmp(con, "0") == 0);
    c.max_bytes = ParseU64(std::getenv("SGL_KERNEL_NPU_LOG_MAX_BYTES"), c.max_bytes);
    c.max_files = static_cast<int>(ParseU64(std::getenv("SGL_KERNEL_NPU_LOG_MAX_FILES"), 3));
    if (c.max_files < 0) c.max_files = 0;
    Cfg() = c;
    LevelCache().store(static_cast<int>(c.level), std::memory_order_relaxed);
    Initialized().store(true, std::memory_order_relaxed);
}

void EnsureInit() {  // may allocate/throw; Write() catches
    if (!Initialized().load(std::memory_order_relaxed)) {
        std::lock_guard<std::mutex> lock(Mu());
        if (!Initialized().load(std::memory_order_relaxed)) LoadLocked();
    }
}

std::string Timestamp() {
    std::time_t t = std::time(nullptr);
    std::tm tm{};
#if SGL_LOG_POSIX
    localtime_r(&t, &tm);
#else
    localtime_s(&tm, &t);
#endif
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S", &tm);
    return buf;
}

long Pid() noexcept {
#if SGL_LOG_POSIX
    return static_cast<long>(::getpid());
#else
    return 0;
#endif
}

// Rotate `path` -> path.1 -> path.2 ... keeping max_files rotated files.
// Caller must hold Mu() and the fixed "<path>.lock" flock.
void RotateLocked(const std::string& path, int max_files) {  // may allocate; Write() catches
    if (max_files <= 0) {
        std::remove(path.c_str());
        return;
    }
    std::remove((path + "." + std::to_string(max_files)).c_str());
    for (int i = max_files - 1; i >= 1; --i) {
        std::rename((path + "." + std::to_string(i)).c_str(),
                    (path + "." + std::to_string(i + 1)).c_str());
    }
    std::rename(path.c_str(), (path + ".1").c_str());
}

void WriteFileLocked(const Config& cfg, const std::string& line) {  // Write() catches
#if SGL_LOG_POSIX
    // Serialize across processes on a FIXED sidecar lock file
    // ("<file>.lock", never renamed), held from before opening the data
    // file until after closing it. Locking the data file itself is not
    // enough: rotation closes and renames it, which drops the lock and
    // leaves other processes appending to the renamed inode while a new
    // file takes the path -- records are lost or files overshoot.
    // (Verified: 8 processes x 200 records, 4 KiB rotation, 20 rounds:
    // data-file lock lost 663 records; fixed .lock lost none.)
    const std::string lock_path = cfg.file + ".lock";
    int lock_fd = ::open(lock_path.c_str(), O_WRONLY | O_CREAT, 0644);
    if (lock_fd >= 0) ::flock(lock_fd, LOCK_EX);
    // If the lock file cannot be opened (e.g. read-only directory) fall
    // through unlocked: logging is best-effort and must not fail the op.
    int fd = ::open(cfg.file.c_str(), O_WRONLY | O_CREAT | O_APPEND, 0644);
    if (fd >= 0) {
        struct stat st {};
        if (::fstat(fd, &st) == 0 && cfg.max_bytes > 0 &&
            static_cast<uint64_t>(st.st_size) + line.size() > cfg.max_bytes &&
            st.st_size > 0) {
            ::close(fd);
            RotateLocked(cfg.file, cfg.max_files);
            fd = ::open(cfg.file.c_str(), O_WRONLY | O_CREAT | O_APPEND, 0644);
        }
    }
    if (fd >= 0) {
        const char* p = line.data();
        size_t left = line.size();
        while (left > 0) {
            ssize_t n = ::write(fd, p, left);
            if (n <= 0) break;
            p += n;
            left -= static_cast<size_t>(n);
        }
        ::close(fd);
    }
    if (lock_fd >= 0) {
        ::flock(lock_fd, LOCK_UN);
        ::close(lock_fd);
    }
#else
    if (FILE* fp = std::fopen(cfg.file.c_str(), "a")) {
        std::fwrite(line.data(), 1, line.size(), fp);
        std::fclose(fp);
    }
#endif
}

}  // namespace

std::atomic<int>& LevelCache() noexcept {
    // Seed from the environment so the very first Enabled() check already
    // honours SGL_KERNEL_NPU_LOG_LEVEL (full config loads lazily in Write).
    static std::atomic<int> v{
        static_cast<int>(ParseLevel(std::getenv("SGL_KERNEL_NPU_LOG_LEVEL")))};
    return v;
}

void ReloadConfigFromEnv() noexcept {
    try {
        std::lock_guard<std::mutex> lock(Mu());
        LoadLocked();
    } catch (...) {
        // Keep the previous config; never throw (e.g. bad_alloc on a very
        // long log path must not terminate the process).
    }
}

void Write(Level level, const char* tag, const std::string& message) noexcept {
    try {
        EnsureInit();
        std::lock_guard<std::mutex> lock(Mu());
        const Config& cfg = Cfg();
        if (static_cast<int>(level) > static_cast<int>(cfg.level)) return;
        std::ostringstream oss;
        oss << Timestamp() << " [" << LevelName(level) << "] [pid=" << Pid()
            << " tid=" << std::this_thread::get_id() << "] [" << (tag ? tag : "-")
            << "] " << message << "\n";
        const std::string line = oss.str();
        if (cfg.console) {
            std::fwrite(line.data(), 1, line.size(), stderr);
            std::fflush(stderr);
        }
        if (!cfg.file.empty()) WriteFileLocked(cfg, line);
    } catch (...) {
        // Never throw into a kernel call path.
    }
}

}  // namespace logging
}  // namespace sgl_kernel_npu
