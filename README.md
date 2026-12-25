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

For repeat builds, keep `build/third_party/`. `setup.py` automatically reuses matching, verified third-party artifacts and prints `Third-party cache hit` for each match. `--make-clean` preserves this directory.

The `Publish third-party binaries` workflow keeps prebuilt third-party archives on OBS. When a push to `main` changes a file under `third_party/profiles/` (a commit, an operator list, a command or a new unit; comment-only edits do not count), every Release target that builds the units defined by that file recompiles them from source, packages each as `<name>-<commit>_cann-<X.Y.Z>_<provider>_<machine>.zip` and uploads it to `https://sglang.obs.cn-north-4.myhuaweicloud.com/sgl-kernel-npu/`. Dispatch the workflow manually to publish every unit, or only the listed profile names, without waiting for a profile change. Pull requests that change the profiles or the workflow itself run it as a dry run: the archives are built and attached to the run as artifacts, but nothing is uploaded.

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
