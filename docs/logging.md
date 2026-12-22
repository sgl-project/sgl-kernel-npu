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
- Safe for multi-threaded and multi-process use: per-record writes go through
  an in-process mutex plus a single `O_APPEND` write, and rotation is
  serialized across processes with an advisory lock (`<path>.lock`); a
  process whose file handle was rotated away by another rank detects the
  inode change on its next record and reopens the active file. The module
  never throws, including on device-error paths, and remains usable from
  static destructors during process exit.

## Usage in code

```cpp
#include "sgl_log.h"

SGL_LOG_DEBUG("causal_conv1d entry: x=%zdx%zd dtype=%d",
              (ssize_t)(x.defined() && x.dim() > 0 ? x.size(0) : -1),
              (ssize_t)(x.defined() && x.dim() > 1 ? x.size(1) : -1),
              (int)(x.defined() ? static_cast<int>(x.scalar_type()) : -1));
SGL_LOG_INFO("falling back to the native path for head_dim=%d", head_dim);
SGL_LOG_WARN("slow path selected: num_tokens=%d", num_tokens);
SGL_LOG_ERROR("kernel %s launch failed: %s", name.c_str(), e.what());
```

Arguments of disabled log sites are not evaluated, so expensive expressions
are safe to pass. **Enabled sites evaluate their arguments eagerly**: the
operator-entry `DEBUG` sites in this repository pass guarded expressions
(`defined()` / dimension checks), so an undefined tensor or one with fewer
dimensions than the format indexes cannot make the log call throw, even
though the entry logs run before input validation. If you add new log sites,
guard log-only expressions the same way.
Recommended usage by level:

| Level | What to log |
|---|---|
| `DEBUG` | operator entry with shape / dtype / configuration |
| `INFO` | fallback and slow-path selection |
| `WARN` | recoverable anomalies (clamped shapes, degraded modes) |
| `ERROR` | enriched context next to `TORCH_CHECK` failures (the existing error text stays unchanged) |

`EXEC_KERNEL_CMD` in `csrc/utils/torch_helper.h` logs every kernel launched
through that helper at `DEBUG` and every launch failure at `ERROR` with the
original exception re-raised unchanged. Two registered paths bypass the
helper and carry their own points: the SiTU adapter
(`csrc/activation/situ_mxfp8_quant/torch_adapter.cpp`, which calls `RunOpApi`
directly) and the CCE causal_conv1d adapter (`csrc/cce/causal_conv1d/
torch_adapter.cpp`, which calls its CCE launcher directly) each log an
operator-entry `DEBUG` line and an `ERROR` line beside the failing check.
Operators that pass straight through to `torch_npu` (such as `fast_gelu`)
do not enter repository C++ code and are outside this instrumentation.

## Environment variables

| Variable | Values (default) | Meaning |
|---|---|---|
| `SGL_KERNEL_NPU_LOG_LEVEL` | `ERROR`, `WARN`, `INFO`, `DEBUG` (default `WARN`) | minimum level that is emitted |
| `SGL_KERNEL_NPU_LOG_FILE` | path (default empty) | enable file output at this path |
| `SGL_KERNEL_NPU_LOG_TO_CONSOLE` | `1`/`0` (default `1`) | enable stderr console output. Only the literal value `0` disables the console; any other value — including `false` or `off` — is treated as enabled |
| `SGL_KERNEL_NPU_LOG_MAX_SIZE_MB` | positive integer (default `16`) | rotation threshold per file, in MiB (the unit is MiB despite the MB in the name); very large values are clamped to a safe upper bound |
| `SGL_KERNEL_NPU_LOG_MAX_FILES` | positive integer (default `3`, clamped to `256`) | number of rotated segments kept; values above 256 are clamped because rotation renames every segment while holding the cross-process lock |

Rotation renames `name` to `name.1`, `name.1` to `name.2`, and so on, keeping
the active file plus at most `SGL_KERNEL_NPU_LOG_MAX_FILES` rotated segments
(a full set occupies `MAX_FILES + 1` files on disk); the oldest segment is
deleted. The rotation decision reads the file's real size (`fstat`) while
holding the lock, so records that other ranks appended between our writes
count toward the threshold, and a failed rotation keeps the truthful size
instead of resetting it. When several processes write the same file, every
write and every rotation runs under an exclusive advisory lock on
`<path>.lock`; if the lock file cannot be opened or locked, the record goes
to the console only and the shared file is skipped rather than written
without mutual exclusion. Per-record line atomicity on local filesystems
comes from the single `O_APPEND` write. The lock file itself is not a log
segment.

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
so the default configuration adds no measurable overhead. This was measured
on an instrumented operator (`causal_conv1d`, which goes through the logging
sites in this module): host submission time per call, 2000 calls per round,
two rounds per build, the unpatched build versus this PR at the default
`WARN` level. Unpatched measured 28.4/26.2/20.2 us (mean/p50/min; the second
round's mean and p50 were inflated to 116.4/116.25 us by a transient host
load spike, while its min stayed at 29.2 us); the patched build measured
30.4/28.5/21.3 us and 27.2/24.9/19.6 us. The difference between the two
builds is smaller than the spread between consecutive rounds of the same
build, so the default configuration adds no observable overhead. (A plain
`fast_gelu` benchmark is not suitable for this measurement: it calls
`torch_npu` directly and bypasses the logging sites.) Enabling `DEBUG`
intentionally adds per-call work and is not a benchmarking configuration.

## Tests

`tests/cpp/test_sgl_log.cpp` covers level filtering, console toggling, file
output, rotation, multi-threaded and multi-process writers, concurrent
multi-process rotation through several generations, clamping of oversized
numeric settings, lazy argument evaluation, and an exact-limit interleaving
case where a foreign append between records must still trigger rotation —
all without requiring an NPU; run `tests/cpp/run_tests.sh`. Each run
executes in a private temporary directory with inherited log settings
cleared, and each case runs in its own process invocation because the
configuration is parsed lazily once per process.
