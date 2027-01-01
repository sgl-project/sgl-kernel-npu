// Standalone tests: level filtering, file output, rotation, concurrency.
// Build: g++ -std=c++17 -pthread -I../include test_logging.cpp ../src/logging.cpp -o test_logging
#include "sgl_kernel_npu/logging.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#define SGL_TEST_POSIX 1
#else
#define SGL_TEST_POSIX 0
#endif

namespace lg = sgl_kernel_npu::logging;

struct Thrower {};
inline std::ostream& operator<<(std::ostream&, const Thrower&) {
    throw std::runtime_error("insertion failed");
}

static std::string Slurp(const std::string& path) {
    std::ifstream in(path);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}
static bool Exists(const std::string& path) { return std::ifstream(path).good(); }
static void SetEnv(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}

int main() {
    const std::string log = "/tmp/sgl_log_test.log";
    for (int i = 0; i <= 5; ++i) std::remove((log + (i ? "." + std::to_string(i) : "")).c_str());

    // 1) Level filtering: WARN default hides INFO/DEBUG, shows WARN/ERROR.
    SetEnv("SGL_KERNEL_NPU_LOG_LEVEL", "WARN");
    SetEnv("SGL_KERNEL_NPU_LOG_FILE", log.c_str());
    SetEnv("SGL_KERNEL_NPU_LOG_CONSOLE", "0");
    SetEnv("SGL_KERNEL_NPU_LOG_MAX_BYTES", "10485760");
    SetEnv("SGL_KERNEL_NPU_LOG_MAX_FILES", "3");
    lg::ReloadConfigFromEnv();
    int evaluated = 0;
    SGL_LOG_DEBUG("t") << "hidden-debug" << ++evaluated;  // args must not evaluate
    SGL_LOG_INFO("t") << "hidden-info";
    SGL_LOG_WARN("t") << "visible-warn";
    SGL_LOG_ERROR("t") << "visible-error";
    assert(evaluated == 0);
    std::string body = Slurp(log);
    assert(body.find("hidden-debug") == std::string::npos);
    assert(body.find("hidden-info") == std::string::npos);
    assert(body.find("visible-warn") != std::string::npos);
    assert(body.find("visible-error") != std::string::npos);

    // 2) DEBUG enables everything.
    SetEnv("SGL_KERNEL_NPU_LOG_LEVEL", "DEBUG");
    lg::ReloadConfigFromEnv();
    SGL_LOG_DEBUG("t") << "now-visible";
    assert(Slurp(log).find("now-visible") != std::string::npos);

    // 3) Rotation: tiny max size, keep 2 rotated files.
    SetEnv("SGL_KERNEL_NPU_LOG_MAX_BYTES", "200");
    SetEnv("SGL_KERNEL_NPU_LOG_MAX_FILES", "2");
    lg::ReloadConfigFromEnv();
    for (int i = 0; i < 30; ++i) SGL_LOG_WARN("rot") << "rotation-line-" << i << " padding-padding";
    assert(Exists(log));
    assert(Exists(log + ".1"));
    assert(!Exists(log + ".3"));

    // 4) Concurrency: 8 threads x 200 lines, no torn lines.
    SetEnv("SGL_KERNEL_NPU_LOG_MAX_BYTES", "104857600");
    lg::ReloadConfigFromEnv();
    std::vector<std::thread> ts;
    for (int t = 0; t < 8; ++t)
        ts.emplace_back([t] {
            for (int i = 0; i < 200; ++i) SGL_LOG_WARN("conc") << "thread-" << t << "-line-" << i;
        });
    for (auto& th : ts) th.join();
    std::istringstream lines(Slurp(log));
    std::string line;
    int conc = 0;
    while (std::getline(lines, line)) {
        if (line.find("[conc]") != std::string::npos) {
            ++conc;
            assert(line.find("thread-") != std::string::npos);
        }
    }
    assert(conc == 1600);

    // 5) A throwing stream insertion must not escape the log expression
    //    or mask the operator's own error that follows it.
    bool original_thrown = false;
    try {
        SGL_LOG_ERROR("t") << "before-check " << Thrower{} << " unreachable";
        throw std::runtime_error("original TORCH_CHECK error");
    } catch (const std::runtime_error& e) {
        original_thrown = std::string(e.what()) == "original TORCH_CHECK error";
    }
    assert(original_thrown);

#if SGL_TEST_POSIX
    // 6) Multi-process rotation: 8 processes x 200 unique records,
    //    4 KiB rotation keeping 256 files. The fixed ".lock" sidecar
    //    must serialize open/rotate/reopen/write/close so no record is
    //    lost, duplicated, torn, or written past the rotation limit.
    //    (Locking the data file itself lost 663/32000 over 20 rounds.)
    const std::string mlog = "/tmp/sgl_log_mp_test.log";
    for (int i = 0; i <= 300; ++i)
        std::remove((mlog + (i ? "." + std::to_string(i) : "")).c_str());
    std::remove((mlog + ".lock").c_str());
    SetEnv("SGL_KERNEL_NPU_LOG_LEVEL", "WARN");
    SetEnv("SGL_KERNEL_NPU_LOG_FILE", mlog.c_str());
    SetEnv("SGL_KERNEL_NPU_LOG_CONSOLE", "0");
    SetEnv("SGL_KERNEL_NPU_LOG_MAX_BYTES", "4096");
    SetEnv("SGL_KERNEL_NPU_LOG_MAX_FILES", "256");
    lg::ReloadConfigFromEnv();
    for (int p = 0; p < 8; ++p) {
        pid_t pid = fork();
        assert(pid >= 0);
        if (pid == 0) {
            lg::ReloadConfigFromEnv();
            for (int i = 0; i < 200; ++i)
                SGL_LOG_WARN("mp") << "proc-" << p << "-line-" << i;
            _exit(0);
        }
    }
    for (int p = 0; p < 8; ++p) {
        int status = 0;
        assert(wait(&status) > 0 && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    }
    std::set<std::string> seen;
    int mp_lines = 0;
    for (int i = 0; i <= 256; ++i) {
        const std::string path = mlog + (i ? "." + std::to_string(i) : "");
        struct stat st {};
        if (stat(path.c_str(), &st) != 0) continue;
        // One record may exceed the threshold only in an otherwise
        // empty file; these records are far below 4 KiB.
        assert(st.st_size <= 4096);
        std::istringstream ls(Slurp(path));
        std::string l;
        while (std::getline(ls, l)) {
            if (l.find("[mp]") == std::string::npos) continue;
            ++mp_lines;
            const size_t pos = l.find("proc-");
            assert(pos != std::string::npos);
            assert(seen.insert(l.substr(pos)).second);  // no duplicates
        }
    }
    assert(mp_lines == 1600);
    assert(static_cast<int>(seen.size()) == 1600);
    std::printf("multi-process rotation: 1600/1600 records, no loss\n");
#endif

    std::printf("all logging tests passed\n");
    return 0;
}
