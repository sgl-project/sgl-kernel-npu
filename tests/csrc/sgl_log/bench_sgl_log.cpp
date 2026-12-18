// Micro-benchmark for the disabled-path cost of csrc/utils/sgl_log.h.
//
// Build & run:
//   c++ -std=c++17 -O2 -pthread -I csrc/utils tests/csrc/sgl_log/bench_sgl_log.cpp -o bench_sgl_log
//   ./bench_sgl_log

#include "sgl_log.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unistd.h>

namespace {

volatile int g_sink = 0;

template <typename Fn>
double MeasureNsPerIteration(const char *name, long long iterations, Fn &&fn)
{
    const auto start = std::chrono::steady_clock::now();
    fn();
    const auto stop = std::chrono::steady_clock::now();
    const double ns = std::chrono::duration<double, std::nano>(stop - start).count();
    std::printf("%-52s %10.3f ns/op\n", name, ns / static_cast<double>(iterations));
    return ns / static_cast<double>(iterations);
}

}  // namespace

int main()
{
    // Simulate a production/benchmark process: WARN level (default), no file.
    setenv("SGL_KERNEL_NPU_LOG_LEVEL", "WARN", 1);
    setenv("SGL_KERNEL_NPU_LOG_TO_CONSOLE", "0", 1);
    ::unsetenv("SGL_KERNEL_NPU_LOG_FILE");
    sglang::logging::ReloadFromEnv();

    const long long iterations = 50000000LL;
    const std::string payload(64, 'x');

    const double baseline = MeasureNsPerIteration("baseline (volatile increment only)", iterations, [&]() {
        for (long long i = 0; i < iterations; ++i) {
            g_sink = static_cast<int>(i & 0x7f);
        }
    });

    const double debug_disabled =
        MeasureNsPerIteration("SGL_LOG_DEBUG disabled (WARN level)", iterations, [&]() {
            for (long long i = 0; i < iterations; ++i) {
                g_sink = static_cast<int>(i & 0x7f);
                SGL_LOG_DEBUG("op[bench] iteration=%lld", i);
            }
        });

    const double debug_disabled_arg =
        MeasureNsPerIteration("SGL_LOG_DEBUG disabled + string arg", iterations, [&]() {
            for (long long i = 0; i < iterations; ++i) {
                g_sink = static_cast<int>(i & 0x7f);
                SGL_LOG_DEBUG("op[bench] payload=%s", payload.c_str());
            }
        });

    const double info_disabled =
        MeasureNsPerIteration("SGL_LOG_INFO disabled (WARN level)", iterations, [&]() {
            for (long long i = 0; i < iterations; ++i) {
                g_sink = static_cast<int>(i & 0x7f);
                SGL_LOG_INFO("op[bench] iteration=%lld", i);
            }
        });

    std::printf("\ndelta DEBUG      vs baseline: %.3f ns/op\n", debug_disabled - baseline);
    std::printf("delta DEBUG(arg) vs baseline: %.3f ns/op\n", debug_disabled_arg - baseline);
    std::printf("delta INFO       vs baseline: %.3f ns/op\n", info_disabled - baseline);
    return 0;
}
