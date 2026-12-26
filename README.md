# SGLang-Kernel-NPU

[中文](README_zh.md) · [Operator API](docs/api/en/API_list.md) · [Build guide](docs/build.md) · [Contributing](docs/developer_guide/contribution_guide.md)

SGLang-Kernel-NPU provides NPU inference operators for [SGLang](https://github.com/sgl-project/sglang), including attention, mixture-of-experts routing, normalization and sampling. In Python, import a public operator from `sgl_kernel_npu.operators` by domain. Each operator documents its arguments, supported architectures and the implementation that `impl="auto"` selects.

## Build and install the operator wheel

Use the **repository-root `setup.py`** to build `sgl-kernel-npu`. Start in the repository root on Linux with the CANN development toolkit, CMake 3.20 or newer, and a Python build environment with matching PyTorch and `torch_npu`. The host compiler must support C++17 for PyTorch versions before 2.14 and C++20 for PyTorch 2.14 or newer. The example uses a common toolkit location and targets **arch 2201**. For **arch 3510**, use `--arch-version 3510`.

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python3 setup.py --arch-version 2201
python3 -m pip install --force-reinstall --no-deps output/sgl_kernel_npu-*.whl
```

By default the wheel includes the Python package, all registered native operators supported on the target architecture and the third-party libraries configured for that CANN version and architecture. To compile a single operator while developing it, select its ID with `--ops`. For prerequisites, third-party selection, standalone CANN installers and a public API test, see the [build and installation guide](docs/build.md).

The default arch 2201 main wheel includes all five operators from the original `attentions` plugin. Use the public APIs in `sgl_kernel_npu.operators`. Applications that still call `torch.ops.attentions.*` can use the separate plugin wheel. See the [API mapping and compatibility build](docs/build.md#migrated-attentions-operators).

Prebuilt packages are available on the [releases page](https://github.com/sgl-project/sgl-kernel-npu/releases). Match the archive to your NPU, CPU architecture, CANN, PyTorch and Python versions.

**Deprecated kernel packaging.** `bash build.sh -a kernels` builds the legacy `sgl-kernel-npu` wheel. Running `bash build.sh` without arguments selects `all`. On arch 2201 this builds the legacy wheel alongside the independent packages. Arch 3510 does not support `all`. Installing the legacy wheel replaces the current `sgl-kernel-npu` installation in the same Python environment. Use the repository-root `setup.py` for new operators. The legacy build still includes `catlass_matmul_basic` when `BUILD_CATLASS_MODULE=ON`.

### Speed up wheel builds

By default, `setup.py` builds third-party dependencies one at a time, then compiles native operators. If the host has CPU and memory to spare, replace the `setup.py` command above with this one. You can also use either parallel build option on its own.

```bash
python3 setup.py --arch-version 2201 -j 16 --third-party-workers 2 --overlap-native
```

- `--third-party-workers 2` runs up to two third-party builds at once.
- `--overlap-native` compiles native operators alongside the third-party builds.

This example runs up to three builds at once, **each with its own `-j 16` setting**. On hosts with limited memory, omit both options.

To reuse compiler results across rebuilds, install [ccache](https://ccache.dev/) and add `--ccache` (or `--ccache /path/to/ccache`). It caches host C/C++ compilations and CANN AscendC kernel compilations. Toggling or switching the ccache executable reconfigures `build/cann` and `build/torch` in place without `--make-clean`, so existing kernel build outputs are kept. If the executable is missing, setup stops with an error.

```bash
python3 setup.py --arch-version 2201 -j 16 --ccache
```

For repeat builds, keep `build/third_party/`. `setup.py` automatically reuses matching, verified third-party artifacts and prints `Third-party cache hit` for each match. `--make-clean` preserves this directory.

To skip compiling third-party dependencies from source, pass `--bin_deps` on Linux (requires `--artifact wheel`). Setup downloads the published archive for the matching CANN version, architecture and source commit instead:

```bash
python3 setup.py --arch-version 2201 --bin_deps all
```

- `--bin_deps all` uses published binaries for every supported third-party module. `--bin_deps NAME[,NAME...]` (alias `--bin-deps`) limits them to the listed modules; unlisted modules still build from source.
- Archives are verified before use and kept at `build/third_party/<archive>.zip`, so later builds reuse the local copy without downloading again. If an archive is unavailable or fails verification, setup falls back to a source build for that module.
- `all` cannot be combined with module names, and module names must match entries in the build plan (otherwise setup reports the available names).
- **This is intended for local developer use only, for quick verification. It is not suitable for release builds**

The same refresh workflow publishes prebuilt third-party archives to OBS. When a push to `main` changes a profile file under `third_party/profiles/` (ignoring `_comment` edits), a builder's `build.py`, or the shared toolchain files, every unit the change covers is rebuilt for each Release target, packaged as `<name>-<commit>_cann-<X.Y.Z>_<provider>_<machine>.zip` and uploaded to `https://sglang.obs.cn-north-4.myhuaweicloud.com/sgl-kernel-npu/`, replacing any archive with the same name. Dispatch the workflow manually with `profiles` set to publish only the listed profile file names, or leave it empty to publish every profile.

GitHub Actions sharing is off by default. Set the repository variable `KERNEL_THIRD_PARTY_CACHE_ENABLED=true` to let the next push to `main` populate the cache. The refresh workflow verifies a wheel before ordinary PR builds and releases can reuse those units. Missing or incompatible units build from source. Set the variable to `false` to disable sharing.

## Other packages in this repository

These components produce separate wheels in `output/`. Run the command for the component you need from the repository root.

| Package | Purpose | Build command |
| --- | --- | --- |
| [DeepEP](python/deep_ep/README.md) | Token dispatch and combine across experts for MoE models. See the component guide for its build prerequisites and target selection. | `bash build.sh -a deepep` |
| [Torch Memory Saver](contrib/torch_memory_saver/README.md) | Pause and resume NPU allocations made inside a PyTorch region. | `bash build.sh -a memory-saver` |

See the [DeepEP performance tables](python/deep_ep/README.md#deepep-ascend-performance) for the benchmark results and test conditions.

## Develop an operator

Start with the [contribution guide](docs/developer_guide/contribution_guide.md) for API registration, an independent reference and public API tests. The [documentation index](docs/README.md) maps those steps to source directories and includes a worked ELU example. The [refactor roadmap](https://github.com/sgl-project/sgl-kernel-npu/issues/887) tracks the wider migration.

For an AI-generated guide to the source code, see [DeepWiki](https://deepwiki.com/sgl-project/sgl-kernel-npu).
