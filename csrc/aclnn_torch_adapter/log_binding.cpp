// Licensed under the BSD 3-Clause License  (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// C ABI for the header-only logging module, exposed through ctypes from
// python/sgl_kernel_npu/sgl_kernel_npu/__init__.py so Python code can change
// the log level / reload the environment at runtime.

#include "sgl_log.h"

#if defined(__GNUC__) || defined(__clang__)
#define SGL_LOG_BINDING_EXPORT __attribute__((visibility("default")))
#else
#define SGL_LOG_BINDING_EXPORT
#endif

extern "C" {

// Returns 1 when `level` ("ERROR"/"WARN"/"WARNING"/"INFO"/"DEBUG" or 0..3) is
// valid and applied, 0 otherwise.
SGL_LOG_BINDING_EXPORT int sgl_log_set_level(const char *level) noexcept
{
    return sglang::logging::SetLevel(level) ? 1 : 0;
}

// Returns the numeric level: ERROR=0, WARN=1, INFO=2, DEBUG=3.
SGL_LOG_BINDING_EXPORT int sgl_log_get_level() noexcept
{
    return static_cast<int>(sglang::logging::GetLevel());
}

SGL_LOG_BINDING_EXPORT void sgl_log_reload_env() noexcept
{
    sglang::logging::ReloadFromEnv();
}

SGL_LOG_BINDING_EXPORT void sgl_log_flush() noexcept
{
    sglang::logging::Flush();
}

}  // extern "C"
