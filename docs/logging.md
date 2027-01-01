# sgl-kernel-npu logging module

Leveled host-side logging for operators (ERROR / WARN / INFO / DEBUG),
configured entirely through environment variables. No device calls are made
on the logging path, so error-path logging still works after a device error.

## Environment variables

| Variable | Values | Default | Meaning |
|---|---|---|---|
| `SGL_KERNEL_NPU_LOG_LEVEL` | `ERROR`/`WARN`/`INFO`/`DEBUG`/`OFF` | `WARN` | Minimum level emitted |
| `SGL_KERNEL_NPU_LOG_FILE` | path | unset | Also append to this file |
| `SGL_KERNEL_NPU_LOG_CONSOLE` | `1`/`0` | `1` | Write to stderr |
| `SGL_KERNEL_NPU_LOG_MAX_BYTES` | bytes | `10485760` (10 MiB) | Rotate when the file would exceed this |
| `SGL_KERNEL_NPU_LOG_MAX_FILES` | count | `3` | Rotated files kept (`log.1` … `log.N`) |

Rotation is size-based: when appending a record would exceed
`SGL_KERNEL_NPU_LOG_MAX_BYTES`, `log.N` is removed, `log.i` becomes
`log.(i+1)`, and the current file becomes `log.1`. Rotation and writes are
serialized with an in-process mutex plus `flock` on a fixed sidecar file
(`<log>.lock`, never renamed), held from before opening the data file
until after closing it; the data file is opened `O_APPEND`. Locking the
data file itself would not survive the rename during rotation. Multiple
threads and multiple processes can therefore share one file on a local
filesystem. Note: `flock` semantics are weak or absent on some network
filesystems (e.g. NFS without a lock manager); use a local path for
multi-process logging. The `.lock` file is left in place and may be
ignored by log collectors.

## Recommended level per scenario

| Scenario | Level | Why |
|---|---|---|
| Production | `WARN` (default) | Fallbacks and errors only; disabled statements cost one atomic load + compare |
| Benchmarking | `WARN` or `OFF` | Same as production; verify with the impact measurement below |
| Development / customer case | `DEBUG` + file | Entry shape/dtype/config per operator, kept in a rotated file |

## Zero-overhead default

A disabled statement evaluates none of its stream arguments:

```cpp
SGL_LOG_DEBUG("layer_norm") << "shape=" << ShapeStr(x);  // ShapeStr not called at WARN
```

The guard is one relaxed atomic load and one integer compare; formatting,
allocation and locking happen only for emitted records. Builds may also
strip levels at compile time with `-DSGL_LOG_COMPILE_LEVEL=<0..4>`.

Logging never throws into the operator call path: construction, stream
insertion (including a throwing `operator<<` or allocation failure while
formatting) and the write itself are all caught internally, so an
`SGL_LOG_ERROR` before a `TORCH_CHECK` cannot mask the original error.
Normal-path conditions (e.g. an optional argument left at its default)
are logged at DEBUG, not WARN, so the default level stays silent.

## Adoption pattern per operator

```cpp
SGL_LOG_DEBUG(kOpName) << "entry shape=" << x.sizes() << " dtype=" << x.dtype();
if (fallback) SGL_LOG_WARN(kOpName) << "falling back to slow path: " << reason;
if (status != ACL_SUCCESS) {
    SGL_LOG_ERROR(kOpName) << "aclnn failed, status=" << status;
    TORCH_CHECK(status == ACL_SUCCESS, ...);  // existing text unchanged
}
```

## Build integration

`csrc/utils/logging/include/sgl_kernel_npu/logging.h` + `csrc/utils/logging/logging.cpp` are added to a small static
library `sgl_kernel_npu_logging` linked by every operator host target;
see `csrc/utils/logging/CMakeLists.txt`. The module depends only on the
C++17 standard library and POSIX file APIs — no torch, no CANN headers —
so it also builds and tests on a plain CPU host.
