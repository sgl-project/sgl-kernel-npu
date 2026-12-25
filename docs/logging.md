# Logging module · 日志模块

`csrc/utils/sgl_log.h` is a header-only C++17 logging module for `sgl-kernel-npu`
host operators and Torch adapters. It provides leveled logging
(`ERROR` / `WARN` / `INFO` / `DEBUG`), console output, file output, size-based
log rotation, and runtime level configuration, with **zero allocation and zero
synchronization on the disabled path**.

`csrc/utils/sgl_log.h` 是 `sgl-kernel-npu` 的 C++17 纯头文件日志模块，提供分级日志
（`ERROR` / `WARN` / `INFO` / `DEBUG`）、控制台输出、文件输出、按大小轮转、运行时调整级别；
**日志关闭（低于当前级别）时不分配内存、不加锁**。

## Quick start · 快速启用

The module is disabled for output by default at the `WARN` level: only `WARN` and
`ERROR` records are emitted, to `stderr` only, and no file is opened.

默认输出级别为 `WARN`，且只写 `stderr`，不会创建日志文件。

```bash
# Enable INFO/DEBUG console logs for one run
SGL_KERNEL_NPU_LOG_LEVEL=DEBUG \
python your_script.py

# Write logs to a rotating file as well
SGL_KERNEL_NPU_LOG_LEVEL=INFO \
SGL_KERNEL_NPU_LOG_FILE=/tmp/sgl_kernel_npu.log \
SGL_KERNEL_NPU_LOG_MAX_SIZE_MB=100 \
SGL_KERNEL_NPU_LOG_MAX_FILES=5 \
python your_script.py

# File only (silence the console)
SGL_KERNEL_NPU_LOG_LEVEL=INFO \
SGL_KERNEL_NPU_LOG_TO_CONSOLE=0 \
SGL_KERNEL_NPU_LOG_FILE=/var/log/sgl_kernel_npu.log \
python your_script.py
```

Environment variables are read once when the library is loaded (before Python
starts executing user code), so they must be set in the environment of the
process — not with `os.environ[...] = ...` after importing the extension. For
in-process changes, use the Python API `set_log_level` / `reload_log_env` or the
C++ API below.

环境变量在库加载时读取一次，因此需在进程启动环境中设置，而不是在 Python 里导入扩展后再改
`os.environ`。运行时修改级别请使用下述 Python API（`set_log_level` / `reload_log_env`）或
C++ API。

```python
from sgl_kernel_npu import set_log_level, get_log_level, reload_log_env, flush_logs

set_log_level("DEBUG")          # or 0..3; raises ValueError for unknown levels
print(get_log_level())          # "DEBUG"
reload_log_env()                # re-read SGL_KERNEL_NPU_LOG_* after os.environ changes
flush_logs()                    # fsync the active log file
```

## Environment variables · 环境变量

| Variable | Values | Default | Meaning |
| --- | --- | --- | --- |
| `SGL_KERNEL_NPU_LOG_LEVEL` | `ERROR`, `WARN`/`WARNING`, `INFO`, `DEBUG` (case-insensitive) or `0`..`3` | `WARN` | Minimum level to emit. `ERROR`=0, `WARN`=1, `INFO`=2, `DEBUG`=3. Invalid values fall back to `WARN`. |
| `SGL_KERNEL_NPU_LOG_FILE` | absolute or relative path | empty (no file) | Append-mode log file. Created lazily on the first emitted record; parent directory must exist. Paths longer than 1023 bytes are ignored. |
| `SGL_KERNEL_NPU_LOG_TO_CONSOLE` | `1`/`true`/`on`/`yes` or `0`/`false`/`off`/`no`/`disable`/`disabled` (case-insensitive) | `1` | Emit records to `stderr`. |
| `SGL_KERNEL_NPU_LOG_MAX_SIZE_MB` | positive integer, MiB | `100` | Rotate the active file before a write that would exceed this size. Values are clamped to `[1, 1 TiB]`; `0`, negative numbers, whitespace and trailing garbage keep the default. |
| `SGL_KERNEL_NPU_LOG_MAX_FILES` | integer `1`..`1000` | `5` | Total retained files including the active file. `5` keeps `app.log` plus `app.log.1` .. `app.log.4`. `1` truncates in place without backups. Out-of-range values are clamped; non-digit values keep the default. |

## Record format · 日志格式

```text
[2026-12-16 10:21:05.123] [DEBUG] [pid=12345 tid=12346] [apply_token_bitmask.cpp:42] op[apply_token_bitmask] entry: logits=shape=[32, 128256] dtype=Float device=npu:0 contiguous=true ...
```

| Field | Description |
| --- | --- |
| Timestamp | Local time, millisecond precision (`CLOCK_REALTIME` + `localtime_r`). |
| Level | `ERROR`, `WARN`, `INFO`, `DEBUG`. |
| Process / thread | `pid` and kernel thread id (`gettid`), useful to attribute records from multi-process / multi-threaded callers. |
| Source location | Basename of the source file and line of the `SGL_LOG_*` call. |
| Message | `printf`-style formatted payload. A single `write()` call is used per record so lines from different processes do not interleave mid-record. |

Messages longer than 2047 bytes are truncated and always end with a newline. A
single record is at most 4096 bytes.

## Runtime API · 运行时接口

```cpp
#include "sgl_log.h"

using sglang::logging::Level;

sglang::logging::SetLevel(Level::INFO);          // or SetLevel("debug")
auto current = sglang::logging::GetLevel();      // Level::INFO
bool enabled = sglang::logging::IsEnabled(Level::DEBUG); // false
sglang::logging::ReloadFromEnv();                // re-read all SGL_KERNEL_NPU_LOG_* variables
sglang::logging::Flush();                        // fsync the active log file (when open)
```

`SetLevel(Level)` ignores out-of-range enum values and falls back to the default
`WARN` level; `SetLevel(const char*)` returns `false` and leaves the current
level unchanged for unknown strings.

The same operations are available from Python as `sgl_kernel_npu.set_log_level`,
`get_log_level`, `reload_log_env` and `flush_logs` (backed by a small exported C
ABI in `csrc/aclnn_torch_adapter/log_binding.cpp`).

Macros:

```cpp
SGL_LOG_ERROR("op[foo] invalid dtype=%s", name.c_str());
SGL_LOG_WARN("op[foo] tiling cache full (%u/%u), falling back to per-call copy", used, cap);
SGL_LOG_INFO("op[foo] using padded vocab=%ld (slow path)", padded);
SGL_LOG_DEBUG("op[foo] entry: x=%s", DescribeTensor(x).c_str());
```

* Format arguments are evaluated **only** when the level is enabled, so expensive
  expressions such as `DescribeTensor(x).c_str()` cost nothing in production at
  the default `WARN` level.
* The check is a single relaxed atomic load of an inline variable, so a disabled
  call compiles down to a predictable branch and never acquires a lock or
  formats text.
* `SGL_LOG_*` never throws, never deadlocks, and works on device error paths. It
  does not depend on Torch or ACL headers, so it is safe to call while handling
  an ACL/runtime failure. Internal format errors and failed syscalls are
  silently ignored.
* `DescribeTensor` (in `sgl_tensor_desc.h`, included by `torch_helper.h`) prints
  `shape`, `dtype`, `device`, and `contiguous` without reading tensor data on the
  NPU, so it is safe for NPU and CPU tensors. Optionals log as `none` and
  `at::TensorList` logs its size and first element.
* Define `SGL_LOG_DISABLE` at compile time to compile every `SGL_LOG_*` statement
  out completely for release builds.

## File output and rotation · 文件输出与轮转

* The log file and its `.lock` file are opened with `O_APPEND | O_CREAT |
  O_CLOEXEC | O_NOFOLLOW` (and the lock file with `O_RDWR`) and written
  synchronously under a process-local mutex.
* **Multi-process safety**: every process sharing the same `SGL_KERNEL_NPU_LOG_FILE`
  also opens a sibling `<file>.lock` and takes `flock(LOCK_EX)` for the
  size-check / rotate / write section. The active file size is refreshed with
  `fstat` under the lock, so processes see each other's appends. Rotation is
  done as `app.log` → `app.log.1` → ... → `app.log.(N-1)`; the oldest file is
  removed. With `MAX_FILES=1` the active file is truncated in place.
* If another process (or the user) renames/replaces or removes the file, the
  writer detects the changed inode and reopens the configured path on the next
  write instead of writing into the unlinked inode.
* The log file is created on the first emitted record. If opening fails (for
  example, a missing directory or no permission), console logging continues and
  no exception is raised.
* Sink objects are intentionally never destroyed at static teardown, so logging
  from global destructors or late error paths cannot crash the process.
* **Fork safety**: a `pthread_atfork` child handler replaces the sink mutexes and
  closes inherited log/lock descriptors, so logging after `fork()` from a
  multi-threaded process cannot deadlock on a parent-held mutex or release the
  parent's `flock` lock. Console output blocks `SIGPIPE` around `write()` to
  `stderr`, so a closed stderr pipe does not terminate the process.

## Recommended level per scenario · 各场景推荐级别

| Scenario | Recommended `SGL_KERNEL_NPU_LOG_LEVEL` | Notes |
| --- | --- | --- |
| Development / writing a new operator | `DEBUG` | Entry tensor shapes/dtypes, kernel launch parameters, tiling decisions. |
| Debugging a correctness or shape failure | `DEBUG` + `SGL_KERNEL_NPU_LOG_FILE` | Keep the file to inspect interleaved multi-process traces with `pid`/`tid`. |
| Troubleshooting a production hang / crash | `INFO` (or `WARN` + file) | Fallback, slow-path, clamp and input-validation context. |
| Normal production serving | `WARN` (default) | Only recoverable anomalies and error context; no file I/O unless `SGL_KERNEL_NPU_LOG_FILE` is set. |
| Latency/throughput benchmarking | `ERROR` | Disabled checks still cost one relaxed load per call site; `ERROR` keeps output essentially silent. |
| Release builds without diagnostics | `ERROR` + `SGL_KERNEL_NPU_LOG_TO_CONSOLE=0` | Fully silent except on failures. |

## Adoption in operators · 算子适配

The logging is wired in at four layers so every host code path has diagnostics:

1. **Central kernel launch** (`EXEC_KERNEL_CMD` in `csrc/utils/torch_helper.h`):
   every direct-launch operator logs a `DEBUG` record with the kernel name and
   `blockdim`, and an `ERROR` record with the exception text if the launch
   throws (the original exception is rethrown unchanged).
2. **Direct-launch host operators** (`csrc/*/op_host/*.cpp`, `csrc/data_move/*`,
   `csrc/norm/layer_norm/*`, `csrc/verification` targets): each `HOST_API`
   entry logs a `DEBUG` record with input shapes/dtypes through
   `DescribeTensor`; input-validation errors log an enriched `ERROR` record
   before the existing `TORCH_CHECK` / `throw` without modifying the
   user-visible error text; slow paths (vocab padding, tiling clamp) log
   `INFO`/`WARN`; tiling capture-cache overflow logs `WARN`.
3. **Torch adapters** (`csrc/*/torch_adapter.cpp`, including `csrc/attention`,
   `csrc/activation`, `csrc/mem_cache`, `csrc/mamba`, `csrc/lora`, `csrc/cce`,
   `csrc/indexer`, `csrc/moe`, `csrc/matmul`, `csrc/embedding`, `csrc/sampler`,
   `csrc/speculative`): each `TORCH_LIBRARY_IMPL` operator logs an `entry`
   `DEBUG` record carrying the public op name and, for the first up to five
   tensor arguments, `DescribeTensor` shape/dtype/device/contiguous details.
   `rain_fusion_attention` host launch also logs configuration and `ERROR`
   context on ACLNN failures; `shm_allocator` logs create/register/failure
   details.
4. **Host metadata operators** (`sparse_attn_sharedkv_metadata_host`,
   `kv_quant_sparse_attn_sharedkv_metadata_host`): entry `DEBUG` with the
   head/layout/batch configuration.

Examples of specific adopted behavior:

| Operator / path | Log points |
| --- | --- |
| `alloc_extend` | `DEBUG` entry; `ERROR` with all tensor dtypes before the int64-only `throw`. |
| `build_tree_efficient` | `DEBUG` entry with `topk`/`depth`/`draft_token_num`/`tree_mask_mode`; `ERROR` before `Not implemented` and invalid-dtype errors. |
| `cache_loc_assign` / `cache_loc_update` | `DEBUG` entry; `ERROR` with the dtype combination before `invalid_argument`. |
| `apply_token_bitmask` | `DEBUG` entry; `DEBUG` on empty selection; `INFO` when the vocab is padded to the 256 alignment (slow path); `WARN` when the computed tile length is clamped. |
| `causal_conv1d` / `causal_conv1d_update` / `lightning_indexer` | `DEBUG` entry; `WARN` when the tiling capture cache (`MAX_CAPTURE_NUM`) is full and each call falls back to reloading tiling data. |
| `compressor` | `DEBUG` entry; `INFO` when `CalcWorkSpace` returns 0 and falls back to tiling size; `INFO` on the `EMPTY_X` early-return path. |
| `batch_matmul_transpose` | `DEBUG` entry; `ERROR` on dtype mismatch and out-of-range `batchIdx`. |
| `cce` sparse flash attention dispatch | `DEBUG` per dispatch; `ERROR` for invalid shape or unsupported head count. |
| All aclnn/CCE operators | `DEBUG` entry in every Torch adapter; `ERROR` on launch exception for direct-launch kernels. |

## Tests · 测试

`tests/csrc/sgl_log/test_sgl_log.cpp` is a standalone C++17 test suite covering
environment parsing (including strict numeric parsing and overlong paths),
level filtering, runtime level validation, record format, lazy argument
evaluation, append mode, rotation (including `MAX_FILES=1`), invalid
configuration robustness, console enable/disable, symlink log paths ignored
(`O_NOFOLLOW`), flush behavior, concurrent multi-thread / multi-process writes
(with rotation), broken stderr pipe (`SIGPIPE`) handling, and fork-while-logging
from another thread. `tests/csrc/sgl_log/test_sgl_log_disabled.cpp` verifies
that `SGL_LOG_DISABLE` compiles all `SGL_LOG_*` statements (and their arguments)
out with `-Wall -Wextra -Werror`. `tests/python/sgl_kernel_npu/test_sgl_log.py`
runs both C++ tests and exercises the Python runtime level API when the wheel is
installed.

```bash
# Directly
c++ -std=c++17 -pthread -I csrc/utils tests/csrc/sgl_log/test_sgl_log.cpp -o /tmp/test_sgl_log
/tmp/test_sgl_log /tmp/sgl_log_scratch
c++ -std=c++17 -DSGL_LOG_DISABLE -Wall -Wextra -Werror -I csrc/utils \
    tests/csrc/sgl_log/test_sgl_log_disabled.cpp -o /tmp/test_sgl_log_disabled
/tmp/test_sgl_log_disabled

# Through pytest
pytest tests/python/sgl_kernel_npu/test_sgl_log.py -q
```

## Notes and limitations · 说明与限制

* The module targets POSIX/Linux, matching the supported build platforms of this
  repository (`localtime_r`, `flock`, `gettid`).
* Logging is synchronous; enabling `INFO`/`DEBUG` with a file on a latency-critical
  hot path will serialize writes through a mutex. Use `WARN` (default) or
  `ERROR` for benchmarks and production.
* The module is header-only and adds no link dependency; CMake include paths in
  the legacy and new build systems point at `csrc/utils`. Because the state is
  header-only, each shared object gets its own level/config copies; all
  repository operators are built into the single `libsgl_kernel_npu.so`, and
  third-party extensions that include the header can use the C ABI
  (`sgl_log_set_level` et al.) if they need shared control.
