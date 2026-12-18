// Compile-time opt-out test for csrc/utils/sgl_log.h.
//
// Build & run:
//   c++ -std=c++17 -DSGL_LOG_DISABLE -Wall -Wextra -Werror -I csrc/utils
//       tests/csrc/sgl_log/test_sgl_log_disabled.cpp -o test_sgl_log_disabled
//   ./test_sgl_log_disabled
//
// With SGL_LOG_DISABLE defined, every SGL_LOG_* statement must compile out
// completely so its arguments are never evaluated.

#include "sgl_log.h"

int main()
{
    int evaluated = 0;
    auto expensive = [&evaluated]() -> const char * {
        ++evaluated;
        return "expensive";
    };
    SGL_LOG_ERROR("error %s", expensive());
    SGL_LOG_WARN("warn %s", expensive());
    SGL_LOG_INFO("info %s", expensive());
    SGL_LOG_DEBUG("debug %s", expensive());
    (void)expensive;
    (void)evaluated;
    return evaluated == 0 ? 0 : 1;
}
