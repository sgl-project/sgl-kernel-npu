#pragma once
// Self-contained replacement for CANN's private log/log.h on host builds.
// Uses weak DlogRecord/DlogFlush symbols (same mechanism as
// csrc/attention/compressor/op_host/arch22/compressor_tiling.cpp) so host
// tiling/proto builds never depend on CANN's version-specific dlog paths.
// Error reporting macros (REPORT_INNER_ERR_MSG / REPORT_PREDEFINED_ERR_MSG)
// still come from CANN's public base/err_msg.h, and all OP_LOGE_FOR_INVALID_*
// macros come from upstream mc2_log_compat.h.

#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <string>

#include "base/err_msg.h"
#include "graph/ge_error_codes.h"
#include "graph/types.h"

#ifndef likely
#define likely(x) __builtin_expect(!!(x), 1)
#endif
#ifndef unlikely
#define unlikely(x) __builtin_expect(!!(x), 0)
#endif

#ifndef OP_LOG_DEBUG
#define OP_LOG_DEBUG 0
#define OP_LOG_INFO 1
#define OP_LOG_WARN 2
#define OP_LOG_ERROR 3
#define OP_LOG_EVENT 4
#endif

extern "C" {
void DlogRecord(int32_t moduleId, int32_t level, const char *fmt, ...) __attribute__((weak));
void DlogFlush(void) __attribute__((weak));
}

namespace Ops {
namespace Base {
inline const char *GetOpInfo(const char *op_name)
{
    return op_name != nullptr ? op_name : "nil";
}
inline const char *GetOpInfo(const std::string &op_name)
{
    return op_name.c_str();
}
inline const char *GetOpInfo(char *op_name)
{
    return op_name != nullptr ? op_name : "nil";
}
}  // namespace Base
}  // namespace Ops

namespace sgl_mega_moe_log {
inline void Write(int32_t level, const char *op_name, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
inline void Write(int32_t level, const char *op_name, const char *fmt, ...)
{
    if (op_name == nullptr) {
        op_name = "nil";
    }
    if (fmt == nullptr) {
        return;
    }
    if (level >= OP_LOG_WARN) {
        std::fprintf(stderr, "[MegaMoe][%s] ", op_name);
        va_list args;
        va_start(args, fmt);
        std::vfprintf(stderr, fmt, args);
        va_end(args);
        std::fprintf(stderr, "\n");
    }
    if (DlogRecord != nullptr) {
        char buffer[2048];
        va_list args;
        va_start(args, fmt);
        std::vsnprintf(buffer, sizeof(buffer), fmt, args);
        va_end(args);
        DlogRecord(63, level, "[%s] %s", op_name, buffer);
        if (DlogFlush != nullptr) {
            DlogFlush();
        }
    }
}
}  // namespace sgl_mega_moe_log

#define D_OP_LOGE(opname, fmt, ...) \
    ::sgl_mega_moe_log::Write(OP_LOG_ERROR, (::Ops::Base::GetOpInfo(opname)), fmt, ##__VA_ARGS__)
#define D_OP_LOGW(opname, fmt, ...) \
    ::sgl_mega_moe_log::Write(OP_LOG_WARN, (::Ops::Base::GetOpInfo(opname)), fmt, ##__VA_ARGS__)
#define D_OP_LOGI(opname, fmt, ...) \
    ::sgl_mega_moe_log::Write(OP_LOG_INFO, (::Ops::Base::GetOpInfo(opname)), fmt, ##__VA_ARGS__)
#define D_OP_LOGD(opname, fmt, ...) \
    ::sgl_mega_moe_log::Write(OP_LOG_DEBUG, (::Ops::Base::GetOpInfo(opname)), fmt, ##__VA_ARGS__)

#define OP_LOGE_WITHOUT_REPORT(opname, fmt, ...) D_OP_LOGE((opname), fmt, ##__VA_ARGS__)
#define OP_LOGE(opname, fmt, ...)                           \
    do {                                                    \
        D_OP_LOGE((opname), fmt, ##__VA_ARGS__);            \
        REPORT_INNER_ERR_MSG("EZ9999", fmt, ##__VA_ARGS__); \
    } while (0)
#define OP_LOGI(opname, fmt, ...) D_OP_LOGI((opname), fmt, ##__VA_ARGS__)
#define OP_LOGW(opname, fmt, ...) D_OP_LOGW((opname), fmt, ##__VA_ARGS__)
#define OP_LOGD(opname, fmt, ...) D_OP_LOGD((opname), fmt, ##__VA_ARGS__)

#define OP_LOGE_WITH_INVALID_INPUT(opname, param)                                     \
    do {                                                                              \
        D_OP_LOGE((opname), "Parameter %s of operator %s must not be null.", (param), \
                  (::Ops::Base::GetOpInfo(opname)));                                  \
        REPORT_INNER_ERR_MSG("EZ0001", "Parameter %s must not be null.", (param));    \
    } while (0)

#define OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opname, param, reason)                            \
    do {                                                                                           \
        D_OP_LOGE((opname), "Invalid argument %s: %s", (param), (reason));                         \
        REPORT_INNER_ERR_MSG("EZ0026", "Parameter %s is invalid. Reason: %s.", (param), (reason)); \
    } while (0)

#define OP_CHECK_IF(condition, logExpr, returnExpr) \
    do {                                            \
        if (condition) {                            \
            logExpr;                                \
            returnExpr;                             \
        }                                           \
    } while (0)

#define OP_CHECK_NULL_WITH_CONTEXT(context, ptr)                                                                  \
    do {                                                                                                          \
        if ((ptr) == nullptr) {                                                                                   \
            const char *_op_name_ =                                                                               \
                ((context) != nullptr && (context)->GetNodeName() != nullptr) ? (context)->GetNodeName() : "nil"; \
            OP_LOGE_WITHOUT_REPORT(_op_name_, "%s is nullptr!", #ptr);                                            \
            REPORT_INNER_ERR_MSG("EZ0004", "op[%s], %s is nullptr!", _op_name_, #ptr);                            \
            return ge::GRAPH_FAILED;                                                                              \
        }                                                                                                         \
    } while (0)
