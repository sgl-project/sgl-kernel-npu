// Standalone unit tests for csrc/utils/sgl_log.h (no Torch / NPU required).
//
// Build & run:
//   c++ -std=c++17 -pthread -I csrc/utils tests/csrc/sgl_log/test_sgl_log.cpp -o test_sgl_log
//   ./test_sgl_log [scratch_dir]

#include "sgl_log.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <thread>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <csignal>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {

int g_failures = 0;

#define CHECK_TRUE(cond)                                                                                   \
    do {                                                                                                   \
        if (!(cond)) {                                                                                     \
            std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << ": " #cond << std::endl;               \
            ++g_failures;                                                                                  \
        }                                                                                                  \
    } while (false)

#define CHECK_EQ(actual, expected)                                                                         \
    do {                                                                                                   \
        const auto actual_value = (actual);                                                                \
        const auto expected_value = (expected);                                                            \
        if (!(actual_value == expected_value)) {                                                           \
            std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << ": " #actual " == " #expected           \
                      << " (got " << actual_value << ", expected " << expected_value << ")" << std::endl; \
            ++g_failures;                                                                                  \
        }                                                                                                  \
    } while (false)

std::string g_scratch = "/tmp/sgl_log_test";

std::string ScratchFile(const std::string &name, const std::string &subdir = "")
{
    if (subdir.empty()) {
        return g_scratch + "/" + name;
    }
    return g_scratch + "/" + subdir + "/" + name;
}

void MakeSubdir(const std::string &subdir)
{
    const std::string path = g_scratch + "/" + subdir;
    (void)::mkdir(path.c_str(), 0755);
}

bool FileExists(const std::string &path)
{
    struct stat st;
    return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

std::uintmax_t FileSizeBytes(const std::string &path)
{
    struct stat st;
    if (::stat(path.c_str(), &st) != 0) {
        return 0;
    }
    return static_cast<std::uintmax_t>(st.st_size);
}

void ClearLogEnv()
{
    unsetenv("SGL_KERNEL_NPU_LOG_LEVEL");
    unsetenv("SGL_KERNEL_NPU_LOG_FILE");
    unsetenv("SGL_KERNEL_NPU_LOG_TO_CONSOLE");
    unsetenv("SGL_KERNEL_NPU_LOG_MAX_SIZE_MB");
    unsetenv("SGL_KERNEL_NPU_LOG_MAX_FILES");
}

void ConfigureFile(const std::string &path, const char *level = "DEBUG", const char *max_size_mb = nullptr,
                   const char *max_files = nullptr)
{
    ClearLogEnv();
    setenv("SGL_KERNEL_NPU_LOG_FILE", path.c_str(), 1);
    setenv("SGL_KERNEL_NPU_LOG_TO_CONSOLE", "0", 1);
    setenv("SGL_KERNEL_NPU_LOG_LEVEL", level, 1);
    if (max_size_mb != nullptr) {
        setenv("SGL_KERNEL_NPU_LOG_MAX_SIZE_MB", max_size_mb, 1);
    }
    if (max_files != nullptr) {
        setenv("SGL_KERNEL_NPU_LOG_MAX_FILES", max_files, 1);
    }
    sglang::logging::ReloadFromEnv();
}

std::string ReadFile(const std::string &path)
{
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        return "";
    }
    return std::string((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
}

std::size_t CountOccurrences(const std::string &text, const std::string &needle)
{
    std::size_t count = 0;
    std::size_t pos = 0;
    while ((pos = text.find(needle, pos)) != std::string::npos) {
        ++count;
        pos += needle.size();
    }
    return count;
}

std::size_t CountLines(const std::string &text)
{
    if (text.empty()) {
        return 0;
    }
    return CountOccurrences(text, "\n");
}

void TestLevelFiltering()
{
    const std::string path = ScratchFile("levels.log");
    ConfigureFile(path, "WARN");
    SGL_LOG_ERROR("error-%d", 1);
    SGL_LOG_WARN("warn-%d", 2);
    SGL_LOG_INFO("info-%d", 3);
    SGL_LOG_DEBUG("debug-%d", 4);
    const std::string content = ReadFile(path);
    CHECK_TRUE(content.find("[ERROR]") != std::string::npos);
    CHECK_TRUE(content.find("error-1") != std::string::npos);
    CHECK_TRUE(content.find("[WARN]") != std::string::npos);
    CHECK_TRUE(content.find("warn-2") != std::string::npos);
    CHECK_TRUE(content.find("[INFO]") == std::string::npos);
    CHECK_TRUE(content.find("info-3") == std::string::npos);
    CHECK_TRUE(content.find("[DEBUG]") == std::string::npos);
    CHECK_TRUE(content.find("debug-4") == std::string::npos);
    CHECK_EQ(CountLines(content), static_cast<std::size_t>(2));

    // Runtime level change takes effect immediately.
    sglang::logging::SetLevel(sglang::logging::Level::DEBUG);
    SGL_LOG_DEBUG("debug-enabled-%s", "yes");
    CHECK_TRUE(ReadFile(path).find("debug-enabled-yes") != std::string::npos);

    sglang::logging::SetLevel(sglang::logging::Level::ERROR);
    const std::size_t lines_before = CountLines(ReadFile(path));
    SGL_LOG_WARN("should-not-appear");
    SGL_LOG_INFO("should-not-appear");
    CHECK_EQ(CountLines(ReadFile(path)), lines_before);

    // String-based runtime configuration and level names.
    CHECK_TRUE(sglang::logging::SetLevel("info"));
    CHECK_TRUE(sglang::logging::GetLevel() == sglang::logging::Level::INFO);
    CHECK_TRUE(!sglang::logging::SetLevel("no-such-level"));
    CHECK_TRUE(sglang::logging::GetLevel() == sglang::logging::Level::INFO);
}

void TestRecordFormat()
{
    const std::string path = ScratchFile("format.log");
    ConfigureFile(path, "DEBUG");
    SGL_LOG_WARN("shape=[2, 3] value=%d", 7);
    const std::string content = ReadFile(path);
    // [YYYY-MM-DD HH:MM:SS.mmm] [WARN] [pid=P tid=T] [test_sgl_log.cpp:LINE] shape=[2, 3] value=7
    CHECK_TRUE(content.find("] [WARN] [pid=") != std::string::npos);
    CHECK_TRUE(content.find(" tid=") != std::string::npos);
    CHECK_TRUE(content.find("[test_sgl_log.cpp:") != std::string::npos);
    CHECK_TRUE(content.find("shape=[2, 3] value=7\n") != std::string::npos);
    CHECK_TRUE(content.size() > 40 && content[0] == '[');
}

void TestLazyFormatting()
{
    const std::string path = ScratchFile("lazy.log");
    ConfigureFile(path, "ERROR");
    int evaluated = 0;
    auto expensive = [&evaluated]() -> const char * {
        ++evaluated;
        return "expensive";
    };
    SGL_LOG_WARN("value=%s", expensive());
    SGL_LOG_INFO("value=%s", expensive());
    SGL_LOG_DEBUG("value=%s", expensive());
    CHECK_EQ(evaluated, 0);
    CHECK_EQ(CountLines(ReadFile(path)), static_cast<std::size_t>(0));
    SGL_LOG_ERROR("value=%s", expensive());
    CHECK_EQ(evaluated, 1);
}

void TestAppendMode()
{
    const std::string path = ScratchFile("append.log");
    ConfigureFile(path, "INFO");
    SGL_LOG_INFO("first-run");
    // Reconfigure (simulating a new process) must append, not truncate.
    ConfigureFile(path, "INFO");
    SGL_LOG_INFO("second-run");
    const std::string content = ReadFile(path);
    CHECK_TRUE(content.find("first-run") != std::string::npos);
    CHECK_TRUE(content.find("second-run") != std::string::npos);
    CHECK_EQ(CountLines(content), static_cast<std::size_t>(2));
}

void TestRotation()
{
    MakeSubdir("rotate");
    const std::string path = ScratchFile("rot.log", "rotate");
    // 1 MB per file, keep 3 files in total (active + .1 + .2).
    ConfigureFile(path, "INFO", "1", "3");

    const std::string payload(1000, 'x');
    constexpr int kRecords = 3500;  // ~3.5 MB total, forces multiple rotations
    for (int i = 0; i < kRecords; ++i) {
        SGL_LOG_INFO("rec=%05d %s", i, payload.c_str());
    }

    CHECK_TRUE(FileExists(path));
    CHECK_TRUE(FileExists(path + ".1"));
    CHECK_TRUE(FileExists(path + ".2"));
    CHECK_TRUE(!FileExists(path + ".3"));

    const std::uintmax_t max_bytes = 1024ULL * 1024ULL;
    for (const std::string &name : {path, path + ".1", path + ".2"}) {
        const std::uintmax_t size = FileSizeBytes(name);
        CHECK_TRUE(size > 0);
        // A record is appended whole, so a segment may exceed the limit by at
        // most one record (~1.1 KB here).
        CHECK_TRUE(size <= max_bytes + 2048);
        const std::string content = ReadFile(name);
        CHECK_EQ(CountLines(content), CountOccurrences(content, "rec="));
    }
    // The newest record must be in the active file, the oldest dropped.
    CHECK_TRUE(ReadFile(path).find("rec=03499") != std::string::npos);
    CHECK_TRUE(ReadFile(path + ".1").find("rec=00000") == std::string::npos);
    CHECK_TRUE(ReadFile(path).find("rec=00000") == std::string::npos);

    // max_files=1 keeps only the active file.
    MakeSubdir("rotate_single");
    const std::string single_path = ScratchFile("single.log", "rotate_single");
    ConfigureFile(single_path, "INFO", "1", "1");
    for (int i = 0; i < 2200; ++i) {
        SGL_LOG_INFO("single=%05d %s", i, payload.c_str());
    }
    CHECK_TRUE(FileExists(single_path));
    CHECK_TRUE(!FileExists(single_path + ".1"));
    CHECK_TRUE(FileSizeBytes(single_path) <= max_bytes + 2048);
    CHECK_TRUE(ReadFile(single_path).find("single=02199") != std::string::npos);
}

void TestInvalidConfigNeverThrows()
{
    const std::string path = ScratchFile("no_such_directory/nested/bad.log");
    ConfigureFile(path, "DEBUG", "not-a-number", "-5");
    // Invalid file path: must not throw or crash.
    bool threw = false;
    try {
        SGL_LOG_ERROR("bad path %d", 1);
        SGL_LOG_INFO("bad path %d", 2);
    } catch (...) {
        threw = true;
    }
    CHECK_TRUE(!threw);

    // Numeric env parsing is strict: trailing garbage, signs and whitespace
    // fall back to defaults instead of parsing a prefix.
    ClearLogEnv();
    setenv("SGL_KERNEL_NPU_LOG_MAX_FILES", "4abc", 1);
    setenv("SGL_KERNEL_NPU_LOG_MAX_SIZE_MB", "2x", 1);
    sglang::logging::ReloadFromEnv();
    CHECK_EQ(sglang::logging::g_config.max_files, sglang::logging::kDefaultMaxFiles);
    CHECK_EQ(sglang::logging::g_config.max_bytes,
             sglang::logging::kDefaultMaxSizeMB * 1024ULL * 1024ULL);

    ClearLogEnv();
    setenv("SGL_KERNEL_NPU_LOG_MAX_FILES", " 4", 1);
    setenv("SGL_KERNEL_NPU_LOG_MAX_SIZE_MB", "-2", 1);
    sglang::logging::ReloadFromEnv();
    CHECK_EQ(sglang::logging::g_config.max_files, sglang::logging::kDefaultMaxFiles);
    CHECK_EQ(sglang::logging::g_config.max_bytes,
             sglang::logging::kDefaultMaxSizeMB * 1024ULL * 1024ULL);

    // Overlong log file paths are ignored (no truncation to an unrelated path).
    ClearLogEnv();
    const std::string overlong(static_cast<std::size_t>(sglang::logging::kMaxPathLength) + 64, 'a');
    setenv("SGL_KERNEL_NPU_LOG_FILE", overlong.c_str(), 1);
    sglang::logging::ReloadFromEnv();
    CHECK_EQ(sglang::logging::g_config.file_path[0], '\0');

    // Invalid level falls back to WARN.
    ClearLogEnv();
    setenv("SGL_KERNEL_NPU_LOG_LEVEL", "bogus", 1);
    sglang::logging::ReloadFromEnv();
    CHECK_TRUE(sglang::logging::GetLevel() == sglang::logging::Level::WARN);
    CHECK_TRUE(sglang::logging::SetLevel("2"));
    CHECK_TRUE(sglang::logging::GetLevel() == sglang::logging::Level::INFO);
}

void TestLevelValidation()
{
    // Out-of-range enum values fall back to the default WARN level instead of
    // leaving the logger in an undefined state.
    sglang::logging::SetLevel("DEBUG");
    sglang::logging::SetLevel(static_cast<sglang::logging::Level>(99));
    CHECK_TRUE(sglang::logging::GetLevel() == sglang::logging::Level::WARN);
    sglang::logging::SetLevel("ERROR");
    sglang::logging::SetLevel(static_cast<sglang::logging::Level>(-1));
    CHECK_TRUE(sglang::logging::GetLevel() == sglang::logging::Level::WARN);
    sglang::logging::SetLevel("debug");
    CHECK_TRUE(sglang::logging::GetLevel() == sglang::logging::Level::DEBUG);
    sglang::logging::SetLevel(sglang::logging::Level::INFO);
    CHECK_TRUE(sglang::logging::GetLevel() == sglang::logging::Level::INFO);
}

void TestConsoleDisabled()
{
    const int saved_stderr = ::dup(STDERR_FILENO);
    CHECK_TRUE(saved_stderr >= 0);
    int fds[2] = {0, 0};
    CHECK_TRUE(::pipe(fds) == 0);
    ::dup2(fds[1], STDERR_FILENO);
    ::close(fds[1]);

    ClearLogEnv();
    setenv("SGL_KERNEL_NPU_LOG_LEVEL", "INFO", 1);
    setenv("SGL_KERNEL_NPU_LOG_TO_CONSOLE", "0", 1);
    sglang::logging::ReloadFromEnv();
    SGL_LOG_INFO("console-must-be-hidden-%d", 7);
    SGL_LOG_ERROR("console-must-be-hidden-error");

    ::dup2(saved_stderr, STDERR_FILENO);
    ::close(saved_stderr);
    std::string captured;
    char buffer[256];
    ssize_t n = 0;
    while ((n = ::read(fds[0], buffer, sizeof(buffer))) > 0) {
        captured.append(buffer, static_cast<std::size_t>(n));
    }
    ::close(fds[0]);
    CHECK_TRUE(captured.empty());
}

void TestSymlinkLogIgnored()
{
#if defined(__unix__) || defined(__APPLE__)
    MakeSubdir("symlink");
    const std::string target = ScratchFile("target.txt", "symlink");
    const std::string link_path = ScratchFile("link.log", "symlink");
    (void)::unlink(target.c_str());
    (void)::unlink(link_path.c_str());
    CHECK_EQ(::symlink(target.c_str(), link_path.c_str()), 0);

    ConfigureFile(link_path, "ERROR");
    SGL_LOG_ERROR("must-not-follow-symlink");
    // The symlink target must not be created/truncated through O_NOFOLLOW, and
    // the path itself must remain a symlink.
    CHECK_TRUE(!FileExists(target));
    struct stat st;
    CHECK_TRUE(::lstat(link_path.c_str(), &st) == 0 && S_ISLNK(st.st_mode));
    (void)::unlink(link_path.c_str());
#endif
}

void TestFlush()
{
    // Flushing before any file is configured must be a harmless no-op.
    ClearLogEnv();
    sglang::logging::ReloadFromEnv();
    sglang::logging::Flush();

    const std::string path = ScratchFile("flush.log");
    ConfigureFile(path, "INFO");
    SGL_LOG_INFO("flush-record");
    sglang::logging::Flush();
    const std::string content = ReadFile(path);
    CHECK_TRUE(content.find("flush-record") != std::string::npos);
    CHECK_EQ(CountLines(content), static_cast<std::size_t>(1));
}

void CheckWellFormedLines(const std::string &content, const std::string &needle, std::size_t *line_count)
{
    std::size_t count = 0;
    std::size_t bad_lines = 0;
    std::size_t start = 0;
    while (start < content.size()) {
        const std::size_t end = content.find('\n', start);
        if (end == std::string::npos) {
            break;
        }
        const std::string line = content.substr(start, end - start);
        if (line.size() < 40 || line[0] != '[' || line.find("] [INFO] [pid=") == std::string::npos ||
            line.find(needle) == std::string::npos) {
            ++bad_lines;
        }
        ++count;
        start = end + 1;
    }
    CHECK_EQ(bad_lines, static_cast<std::size_t>(0));
    if (line_count != nullptr) {
        *line_count = count;
    }
}

void TestConcurrentThreads()
{
    const std::string path = ScratchFile("threads.log");
    ConfigureFile(path, "INFO");
    constexpr int kThreads = 8;
    constexpr int kPerThread = 400;
    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([t]() {
            for (int i = 0; i < kPerThread; ++i) {
                SGL_LOG_INFO("thread=%d iter=%04d", t, i);
            }
        });
    }
    for (auto &thread : threads) {
        thread.join();
    }
    const std::string content = ReadFile(path);
    std::size_t lines = 0;
    CheckWellFormedLines(content, "thread=", &lines);
    CHECK_EQ(lines, static_cast<std::size_t>(kThreads * kPerThread));
}

void TestConcurrentProcesses()
{
    const std::string path = ScratchFile("processes.log");
    ConfigureFile(path, "INFO");
    constexpr int kChildren = 4;
    constexpr int kPerChild = 300;
    std::vector<pid_t> children;
    for (int p = 0; p < kChildren; ++p) {
        const pid_t pid = ::fork();
        if (pid == 0) {
            for (int i = 0; i < kPerChild; ++i) {
                SGL_LOG_INFO("proc=%d iter=%04d", p, i);
            }
            ::_exit(0);
        }
        CHECK_TRUE(pid > 0);
        if (pid > 0) {
            children.push_back(pid);
        }
    }
    for (const pid_t pid : children) {
        int status = 0;
        (void)::waitpid(pid, &status, 0);
        CHECK_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    }
    const std::string content = ReadFile(path);
    std::size_t lines = 0;
    CheckWellFormedLines(content, "proc=", &lines);
    CHECK_EQ(lines, static_cast<std::size_t>(kChildren * kPerChild));

    // Multiple processes rotating the same file must not produce malformed records.
    MakeSubdir("processes_rotate");
    const std::string mp_path = ScratchFile("mp.log", "processes_rotate");
    ConfigureFile(mp_path, "INFO", "1", "2");
    const std::string payload(1000, 'y');
    children.clear();
    for (int p = 0; p < kChildren; ++p) {
        const pid_t pid = ::fork();
        if (pid == 0) {
            for (int i = 0; i < 600; ++i) {
                SGL_LOG_INFO("mproc=%d iter=%04d %s", p, i, payload.c_str());
            }
            ::_exit(0);
        }
        CHECK_TRUE(pid > 0);
        if (pid > 0) {
            children.push_back(pid);
        }
    }
    for (const pid_t pid : children) {
        int status = 0;
        (void)::waitpid(pid, &status, 0);
        CHECK_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    }
    for (const std::string &name : {mp_path, mp_path + ".1"}) {
        CHECK_TRUE(FileExists(name));
        const std::string mp_content = ReadFile(name);
        std::size_t mp_lines = 0;
        CheckWellFormedLines(mp_content, "mproc=", &mp_lines);
        CHECK_TRUE(mp_lines > 0);
    }
}

void TestEnvironmentParsing()
{
    ClearLogEnv();
    setenv("SGL_KERNEL_NPU_LOG_LEVEL", "debug", 1);
    setenv("SGL_KERNEL_NPU_LOG_MAX_SIZE_MB", "2", 1);
    setenv("SGL_KERNEL_NPU_LOG_MAX_FILES", "4", 1);
    sglang::logging::ReloadFromEnv();
    CHECK_TRUE(sglang::logging::GetLevel() == sglang::logging::Level::DEBUG);
    CHECK_EQ(sglang::logging::g_config.max_bytes, 2ULL * 1024ULL * 1024ULL);
    CHECK_EQ(sglang::logging::g_config.max_files, 4);
    CHECK_TRUE(sglang::logging::g_config.console);

    ClearLogEnv();
    setenv("SGL_KERNEL_NPU_LOG_TO_CONSOLE", "off", 1);
    setenv("SGL_KERNEL_NPU_LOG_MAX_FILES", "99999", 1);
    setenv("SGL_KERNEL_NPU_LOG_MAX_SIZE_MB", "0", 1);
    sglang::logging::ReloadFromEnv();
    CHECK_TRUE(!sglang::logging::g_config.console);
    CHECK_EQ(sglang::logging::g_config.max_files, sglang::logging::kMaxAllowedFiles);
    CHECK_EQ(sglang::logging::g_config.max_bytes, sglang::logging::kDefaultMaxSizeMB * 1024ULL * 1024ULL);
    CHECK_TRUE(sglang::logging::GetLevel() == sglang::logging::Level::WARN);
}

void TestConsoleOutput()
{
    const std::string path = ScratchFile("console.log");
    const int saved_stderr = ::dup(STDERR_FILENO);
    CHECK_TRUE(saved_stderr >= 0);
    int fds[2] = {0, 0};
    CHECK_TRUE(::pipe(fds) == 0);
    ::dup2(fds[1], STDERR_FILENO);
    ::close(fds[1]);

    ClearLogEnv();
    setenv("SGL_KERNEL_NPU_LOG_LEVEL", "INFO", 1);
    setenv("SGL_KERNEL_NPU_LOG_TO_CONSOLE", "1", 1);
    sglang::logging::ReloadFromEnv();
    SGL_LOG_INFO("console-visible-%d", 42);
    sglang::logging::Flush();

    ::dup2(saved_stderr, STDERR_FILENO);
    ::close(saved_stderr);
    std::string captured;
    char buffer[256];
    ssize_t n = 0;
    while ((n = ::read(fds[0], buffer, sizeof(buffer))) > 0) {
        captured.append(buffer, static_cast<std::size_t>(n));
    }
    ::close(fds[0]);
    CHECK_TRUE(captured.find("console-visible-42") != std::string::npos);
    CHECK_TRUE(captured.find("[INFO]") != std::string::npos);
    CHECK_TRUE(!FileExists(path));
}

void TestBrokenConsolePipeDoesNotKillProcess()
{
#if defined(__unix__) || defined(__APPLE__)
    const int saved_stderr = ::dup(STDERR_FILENO);
    CHECK_TRUE(saved_stderr >= 0);
    int fds[2] = {0, 0};
    CHECK_TRUE(::pipe(fds) == 0);
    // Close the read end so writing to stderr raises EPIPE (and SIGPIPE by
    // default) in this process.
    ::close(fds[0]);
    ::dup2(fds[1], STDERR_FILENO);
    ::close(fds[1]);

    ClearLogEnv();
    setenv("SGL_KERNEL_NPU_LOG_LEVEL", "ERROR", 1);
    setenv("SGL_KERNEL_NPU_LOG_TO_CONSOLE", "1", 1);
    sglang::logging::ReloadFromEnv();
    SGL_LOG_ERROR("broken-pipe-%d", 1);
    SGL_LOG_ERROR("broken-pipe-%d", 2);

    ::dup2(saved_stderr, STDERR_FILENO);
    ::close(saved_stderr);
#endif
}

void TestForkWhileLoggingFromThread()
{
#if defined(__unix__) || defined(__APPLE__)
    MakeSubdir("fork_threads");
    const std::string path = ScratchFile("fork.log", "fork_threads");
    ConfigureFile(path, "INFO");
    std::atomic<bool> stop{false};
    std::thread writer([&stop]() {
        while (!stop.load(std::memory_order_relaxed)) {
            SGL_LOG_INFO("parent-thread-record");
        }
    });
    // Give the writer thread a chance to enter the sink.
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    const pid_t pid = ::fork();
    if (pid == 0) {
        // Without the atfork reset a child that inherited a held mutex or
        // lock descriptor would hang or corrupt the parent's flock.
        (void)::alarm(10);
        for (int i = 0; i < 100; ++i) {
            SGL_LOG_INFO("child-after-fork=%03d", i);
        }
        ::_exit(0);
    }
    CHECK_TRUE(pid > 0);
    stop.store(true, std::memory_order_relaxed);
    writer.join();
    int status = 0;
    (void)::waitpid(pid, &status, 0);
    CHECK_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    const std::string content = ReadFile(path);
    CHECK_TRUE(content.find("child-after-fork=099") != std::string::npos);
    // Every line (parent thread and forked child interleaved) must remain a
    // complete, non-interleaved record.
    std::size_t start = 0;
    std::size_t bad_lines = 0;
    std::size_t line_count = 0;
    while (start < content.size()) {
        const std::size_t end = content.find('\n', start);
        if (end == std::string::npos) {
            break;
        }
        const std::string line = content.substr(start, end - start);
        if (line.empty() || line[0] != '[' || line.find("] [INFO] [pid=") == std::string::npos) {
            ++bad_lines;
        }
        ++line_count;
        start = end + 1;
    }
    CHECK_EQ(bad_lines, static_cast<std::size_t>(0));
    CHECK_TRUE(line_count >= 101);
#endif
}

}  // namespace

int main(int argc, char **argv)
{
    if (argc > 1) {
        g_scratch = argv[1];
    } else {
        g_scratch = std::string("/tmp/sgl_log_test_") + std::to_string(static_cast<long long>(::getpid()));
    }
    (void)::mkdir(g_scratch.c_str(), 0755);

    // Keep test output quiet: console starts disabled for file-based tests.
    ClearLogEnv();
    sglang::logging::ReloadFromEnv();

    TestEnvironmentParsing();
    TestLevelFiltering();
    TestRecordFormat();
    TestLazyFormatting();
    TestAppendMode();
    TestRotation();
    TestInvalidConfigNeverThrows();
    TestLevelValidation();
    TestConsoleDisabled();
    TestSymlinkLogIgnored();
    TestFlush();
    TestConcurrentThreads();
    TestConcurrentProcesses();
    TestConsoleOutput();
    TestBrokenConsolePipeDoesNotKillProcess();
    TestForkWhileLoggingFromThread();

    if (g_failures != 0) {
        std::cerr << "test_sgl_log FAILED: " << g_failures << " check(s) failed" << std::endl;
        return 1;
    }
    std::cout << "test_sgl_log OK" << std::endl;
    return 0;
}
