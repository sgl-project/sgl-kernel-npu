# Logging in sgl-kernel-npu

Host-side operators report problems through `TORCH_CHECK`, which is enough to
fail a call but records nothing before the failure. The logging module
(`csrc/utils/sgl_log.h`) adds leveled logging for the kernel repository:

- Levels: `ERROR` / `WARN` / `INFO` / `DEBUG`
- Output: console (stderr) and/or a log file with size-based rotation
- Configured through environment variables, resolved lazily at the first log
  call; no re-parse happens afterwards
- At the default level a disabled log site costs one predictable branch on an
  atomic load: no formatting, no allocation, no lock, no syscall
- Safe for multi-threaded and multi-process use (in-process lock + `O_APPEND`
  per-record writes); never throws, including on device-error paths

## Usage in code

```cpp
#include "sgl_log.h"

SGL_LOG_DEBUG("causal_conv1d entry: x=%zdx%zd dtype=%d", (ssize_t)x.size(0),
              (ssize_t)x.size(1), (int)x.scalar_type());
SGL_LOG_INFO("falling back to the native path for head_dim=%d", head_dim);
SGL_LOG_WARN("slow path selected: num_tokens=%d", num_tokens);
SGL_LOG_ERROR("kernel %s launch failed: %s", name.c_str(), e.what());
```

Arguments of disabled log sites are not evaluated, so expensive expressions
are safe to pass. Recommended usage by level:

| Level | What to log |
|---|---|
| `DEBUG` | operator entry with shape / dtype / configuration |
| `INFO` | fallback and slow-path selection |
| `WARN` | recoverable anomalies (clamped shapes, degraded modes) |
| `ERROR` | enriched context next to `TORCH_CHECK` failures (the existing error text stays unchanged) |

`EXEC_KERNEL_CMD` in `csrc/utils/torch_helper.h` already logs every kernel
launch at `DEBUG` and every launch failure at `ERROR` with the original
exception re-raised, which covers all kernels launched through that helper.

## Environment variables

| Variable | Values (default) | Meaning |
|---|---|---|
| `SGL_KERNEL_NPU_LOG_LEVEL` | `ERROR`, `WARN`, `INFO`, `DEBUG` (default `WARN`) | minimum level that is emitted |
| `SGL_KERNEL_NPU_LOG_FILE` | path (default empty) | enable file output at this path |
| `SGL_KERNEL_NPU_LOG_TO_CONSOLE` | `1`/`0` (default `1`) | enable stderr console output |
| `SGL_KERNEL_NPU_LOG_MAX_SIZE_MB` | positive integer (default `16`) | rotation threshold per file, in MiB (the unit is MiB despite the MB in the name) |
| `SGL_KERNEL_NPU_LOG_MAX_FILES` | positive integer (default `3`) | number of rotated segments kept |

Rotation renames `name` to `name.1`, `name.1` to `name.2`, and so on, keeping
at most `SGL_KERNEL_NPU_LOG_MAX_FILES` segments; the oldest segment is
deleted. When several processes write the same file, each record is written
with a single `O_APPEND` write, which keeps line-level atomicity on local
filesystems; concurrent rotation is tolerated (the last rename wins, and the
affected segment may contain records from more than one process).

## Recommended levels per scenario

| Scenario | `SGL_KERNEL_NPU_LOG_LEVEL` | Why |
|---|---|---|
| Production | `WARN` (default) | quiet; anomalies still visible; zero hot-path cost |
| Benchmarking | `ERROR` | suppresses even anomaly lines so measurements see no logging work |
| Debugging a reported failure | `DEBUG` + `SGL_KERNEL_NPU_LOG_FILE` | full operator entry traces with shapes/dtypes written to a rotating file |
| Development | `INFO` or `DEBUG` on console | fallback/slow-path decisions visible while iterating |

## Performance

The default level disables every `INFO`/`DEBUG` site behind a single
atomic-load comparison, and `WARN` sites in steady-state operators are rare,
so the default configuration adds no measurable overhead (a 4096x4096 bf16
fast_gelu benchmark measured identical per-call latency, 39.8-40.0 us, at
ERROR, WARN and DEBUG levels). Enabling `DEBUG` intentionally adds per-call
work and is not a benchmarking configuration.

## Tests

`tests/cpp/test_sgl_log.cpp` covers level filtering, console toggling, file
output, rotation, multi-threaded and multi-process writers, and lazy argument
evaluation without requiring an NPU; run `tests/cpp/run_tests.sh`.
