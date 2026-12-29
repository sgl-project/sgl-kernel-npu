# Build and install sgl-kernel-npu

[中文](build_zh.md) · [Repository home](../README.md)

Use the [repository-root `setup.py`](../setup.py) to build the `sgl-kernel-npu` Python wheel or a native `.run` installer. Choose a wheel to call operators through Python or Torch. Choose `.run` to install the selected native resources, for example to call a CANN operator directly through ACLNN. The build writes the final path after `ARTIFACT:`.

**Deprecated kernel packaging.** `bash build.sh -a kernels` builds the legacy `sgl-kernel-npu` wheel. Running `bash build.sh` without arguments selects `all`. On arch 2201 this builds the legacy wheel alongside the independent packages. Arch 3510 does not support `all`. Installing the legacy wheel replaces the current `sgl-kernel-npu` installation in the same Python environment. Use the repository-root `setup.py` for new operators. The legacy build still includes `catlass_matmul_basic` when `BUILD_CATLASS_MODULE=ON`.

## Build a wheel

Start in the repository root on Linux. Initialize the CANN development toolkit installed on your build host. The example uses one common installation path. You need CMake 3.20 or newer and a host compiler that supports C++17 for PyTorch versions before 2.14 or C++20 for PyTorch 2.14 or newer. For a wheel, use a Python environment with matching PyTorch and `torch_npu`, Python development headers, `setuptools` and `wheel`. The [release workflow](../.github/workflows/build_and_release.yml) shows the project's build environment and dependency setup.

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python3 setup.py --arch-version 2201
python3 -m pip install --force-reinstall --no-deps output/sgl_kernel_npu-*.whl
```

`2201` and `3510` are explicit build targets. Choose the architecture of the machine that will run the wheel. By default, the command builds all registered native operators that declare support for that architecture and bundles the applicable third-party profiles. The first build of an external dependency needs access to its source repository. Wheel installation with `--no-deps` uses the matching packages already installed in the Python environment.

| Build argument | API documentation |
| --- | --- |
| `--arch-version 2201` | `arch22` |
| `--arch-version 3510` | `arch35` |

### Build a subset

For a local change to `apply_token_bitmask`, build just that native operator and skip the external libraries. Use `--make-clean` when changing the architecture or native selection in the same checkout.

```bash
python3 setup.py --make-clean --arch-version 2201 \
  --ops apply_token_bitmask --without-third-party
python3 -m pip install --force-reinstall --no-deps output/sgl_kernel_npu-*.whl
```

`--ops` selects IDs registered under `csrc/` in this repository. See the [CMake declaration reference for `csrc` operators](developer_guide/csrc_operator_cmake.md). The supported execution units are AI Core, AICPU, host C++ and direct-launch CCE. For example, `--ops apply_token_bitmask,add_example,transfer_mamba_state` selects one AI Core, one AICPU and one host C++ operator. Some declarations also select native dependencies. A CCE selection for arch 3510 uses the toolkit's `bisheng` compiler. The Python APIs, Python implementation sources and target-specific Python providers are staged into the wheel independently of `--ops`. A call to a compiled implementation requires its native code in the wheel.

### Migrated attentions operators

With `--arch-version 2201 --ops all`, the main wheel includes the native implementations of all five operators from the original `attentions` plugin. Import the public functions from `sgl_kernel_npu.operators.attention` or `sgl_kernel_npu.operators.norm`. To build a subset, pass the IDs below to `--ops`. All five native IDs target arch 2201 only.

| Original name in `torch.ops.attentions` | Public API under `sgl_kernel_npu.operators` | Build ID |
| --- | --- | --- |
| `la` | [`attention.la`](api/en/operators/attention/laser_attention.md) | `laser_attention` |
| `ada_block_sparse_attention` | [`attention.ada_block_sparse_attention`](api/en/operators/attention/ada_block_sparse_attention.md) | `ada_block_sparse_attention` |
| `sparse_block_estimate` | [`attention.sparse_block_estimate`](api/en/operators/attention/sparse_block_estimate.md) | `sparse_block_estimate` |
| `rainfusionattention` | [`attention.rain_fusion_attention`](api/en/operators/attention/rain_fusion_attention.md) | `rain_fusion_attention` |
| `layernorm` | [`norm.layer_norm`](api/en/operators/norm/layer_norm.md) | `layer_norm` |

The first three IDs select AI Core kernels. The last two select host adapters that call ACLNN operators provided by CANN.

Applications that still import `attentions` and call `torch.ops.attentions.*` need the separate plugin wheel. The [release workflow](../.github/workflows/build_and_release.yml) continues to build it with `bash build.sh -a attentions`.

### Check the installed wheel

Use the same Python environment in a fresh process. This prints the installed manifest with the build architecture, resolved native IDs and bundled third-party dependencies.

```bash
python3 -c 'from importlib.metadata import distribution; print(distribution("sgl-kernel-npu").locate_file("sgl_kernel_npu/_build_manifest.json").read_text())'
```

To test execution, use the Python environment with the installed wheel, matching PyTorch and `torch_npu`, `pytest` and a visible NPU matching the wheel. This test compares the selected native implementation with the PyTorch reference. Check the passed count and any skip reasons in the pytest summary. Missing PyTorch, missing `torch_npu`, an unavailable NPU or an unsupported device generation can skip cases.

```bash
python3 -m pytest tests/python/operators/sampler/test_apply_token_bitmask.py \
  --impl ascendc --impl-ref torch_native --skip-acc-check=false --enable-perf=false -ra
```

The wheel build tag contains the architecture, `all` or `custom`, a hash of the resolved native IDs and, when present, a fingerprint of the bundled dependencies. These wheels share one distribution name. Installing a different selection replaces the previous one. Restart Python after switching to load the new shared library. See the [API index](api/en/API_list.md) for the implementation names each operator accepts.

## DeepSeek V4.1 runtime wheels for A5

On Ascend 950 (A5, `arch35`), SGLang imports the packages below for the corresponding DeepSeek V4.1 operators. Building `sgl-kernel-npu` with `--arch-version 3510` does not install these packages.

The [SGLang NPU Dockerfile](https://github.com/sgl-project/sglang/blob/234fce5648a79a34d839a834a40f88d31747ddfc/docker/npu.Dockerfile#L163-L177) installs these four wheels on Linux AArch64. Its default CANN 9.2.0 build uses CPython 3.12, `torch==2.13.0`, `torch_npu==2.13.0`, `triton-ascend==3.6.0.post3`, `apache-tvm-ffi==0.1.12` and `tilelang==0.1.15`.

| SGLang path | AArch64 distribution and version | Python import |
| --- | --- | --- |
| FlashMLA sparse prefill and decode | `flash_mla==1.0.0+d19c68a` | `flash_mla` |
| TileKernels Engram and mHC | `tile_kernels==2.2.0` | `tile_kernels.engram`, `tile_kernels.mhc` |
| MegaMoE, MegaGate and MegaMHC | `sgl-deepgemm-ascend==0.1.6+sgl.e6f54c1d3b4e.torch2.13.0.cann92.nosyrk` | `deep_gemm` |
| Indexer top-k with DeepSelect | `deep_select==1.1.0+e90f113.20261222.63804` | `deep_select.interface` |

The `cann92.nosyrk` build provides all three Mega operators on CANN 9.2.0 and 9.3.0.P250. It omits `batched_syrk` because CANN 9.2.0 lacks `aclnnGemmSyrk`. The AArch64 image `quay.io/ascend/sglang:cann9.3.0.P250-950-20261224.post1` ships with `torch_npu==2.13.0.post1` and `sgl-deepgemm-ascend==0.1.6+sgl.c9e670fb7ff9.torch2.13.0.full`. Keep that build if you need `batched_syrk` on P250. The other three wheels match the table.

The separate `deep_gemm_pod` package lacks MegaGate. Avoid installing `deep-gemm` alongside `sgl-deepgemm-ascend` because both provide `deep_gemm`.

Check the packages in the image first. This verifies imports and prints versions without running kernels. If your indexer does not use DeepSelect, omit its import and version query.

```bash
source /usr/local/Ascend/cann/set_env.sh
python3 - <<'PY'
from importlib.metadata import version

import torch_npu
import tilelang.ascend
from deep_gemm import bf16_mega_gate, fp8_fp4_mega_moe, mega_mhc
from deep_select.interface import topk
from flash_mla import flash_mla_sparse_fwd, flash_mla_with_kvcache
from tile_kernels.engram import engram_gate_fwd, fused_weight
from tile_kernels.mhc import mhc_pre_apply_mix_fwd

for name in (
    "flash_mla", "tile_kernels", "sgl-deepgemm-ascend", "deep_select",
    "tilelang", "apache-tvm-ffi", "triton-ascend",
):
    print(name, version(name))
PY
```

If the required packages are missing, prepare the Python dependencies listed above in a fresh environment. For offline installation, copy the [pinned community bundle](https://github.com/vstone-w/sglang-cann93-p250-wheels/tree/5e443a5a9e7f7c0e86cb13e2bbdca7f402aeac79) including `install.sh`, `install.py` and the entire `wheels/` directory. Run the command below from the bundle root. It detects 28 or 32 Cube cores, verifies all four wheels against the [checksums in `wheels/README.md`](https://github.com/vstone-w/sglang-cann93-p250-wheels/blob/5e443a5a9e7f7c0e86cb13e2bbdca7f402aeac79/wheels/README.md#sha-256) and reinstalls them with `--no-deps --force-reinstall`. Repeat the import check after installation.

```bash
bash install.sh
```

## Optional TileLang backends (`arch35` and `arch22`)

TileLang operator implementations under `sgl_kernel_npu/implementation/tilelang/` are **optional pure-Python runtime-JIT backends** with no hard dependency in `setup.py` and no CMake/C++ build changes. Operator discovery probes the environment without importing `tilelang` via `sgl_kernel_npu.operators.utils.tilelang_utils` and falls back to `triton` or `torch_native` when unavailable:

| Architecture | TileLang Backend | Upstream Package | Required Runtime Toolchain | Detection Helper |
| --- | --- | --- | --- | --- |
| `arch35` (Ascend 950) | `SimdVF` / `MixedKernel` (`ascendc`) | [`tile-ai/tilelang-ascend`](https://github.com/tile-ai/tilelang-ascend) (CANN 9.2+, e.g. `tilelang 0.1.16`) | `tilelang/ascend/language/simd.py`, `bisheng`, `ld.lld`, `c_api/asc_simd.h` | `tilelang_available()` |
| `arch22` (Ascend 910B / A2 / A3) | `NPUIR` (`target="npuir"`) | [`tile-ai/tilelang-mlir-ascend`](https://github.com/tile-ai/tilelang-mlir-ascend) (AscendNPU IR) | `tilelang/language/customize_npuir.py`, `bishengir-compile` | `tilelang_npuir_available()` |

- Set `SGL_NPU_DISABLE_TILELANG=1` to disable all TileLang backend dispatch at runtime.
- In CI or local test setup, pass `TILELANG_ASCEND_WHL=/path/or/url/to/tilelang.whl` to `scripts/prepare_kernel_tests.sh` (or use a runner image with TileLang pre-installed).

## Native installer

Use `--artifact run` to build a standalone native installer. Its `--install-path` option selects the installation directory. To load the installed resources, source `vendors/sgl_kernel_npu/bin/set_env.bash` under that directory in the calling shell.

A `.run` contains the selected repository-built native artifacts. AI Core and AICPU selections supply CANN resources. HOST and CCE selections supply static archives that the wheel build links with the Torch adapters into `libsgl_kernel_npu.so`. When installing a package with no AI Core selection (including HOST-only or CCE-only), pass `--force` to the installer. These packages omit the AI Core tiling library. The [native build](../python/sgl_kernel_npu/build_tools/cann.py) uses this flag and then checks the files for the actual selection. A CANN-only `.run` can be built without Torch. A `.run` selecting a HOST implementation also needs PyTorch, `torch_npu` and the Python development headers.

## AICPU

For AICPU operators, the CANN development installation must include its HCC cross-compiler, AICPU headers and static libraries. With CANN 9.2.0, build and install an arch 2201 wheel containing `add_example`.

```bash
python3 setup.py --make-clean --arch-version 2201 --ops add_example \
  --artifact wheel --without-third-party
python3 -m pip install --force-reinstall --no-deps output/sgl_kernel_npu-*.whl
```

With the matching NPU, check the [AddExample API](api/en/operators/examples/add_example.md) through its accuracy test.

```bash
python3 -m pytest tests/python/operators/examples/test_add_example.py \
  --impl aicpu --impl-ref torch_native --skip-acc-check=false --enable-perf=false -ra
```

## Third-party libraries

Wheel builds look up the exact installed CANN release under [`third_party/profiles`](../third_party/profiles). Each JSON profile pins the source repository, revision, build commands and operators for each architecture. The profile selector is its filename without `.json`. For example, the following previews the `ops_transformer` profile for CANN 9.2.0 and arch 3510 without a toolkit, NPU, clone or compilation.

```bash
python3 setup.py --arch-version 3510 --third-party ops_transformer \
  --plan --cann-version 9.2.0
```

To build one native operator and bundle that profile, run the following in the initialized CANN 9.2.0 environment. Profiles may resolve to multiple builds or supply bindings that use another profile's vendor resources. When selecting a subset, include all profiles required by the APIs you plan to call.

```bash
python3 setup.py --make-clean --arch-version 3510 \
  --ops apply_token_bitmask --third-party ops_transformer -j 8
```

By default a release without matching profiles skips external builds. A profile without operators for the chosen architecture is also skipped. Naming an absent profile explicitly is an error. The build stages the dependencies' vendor resources, bindings where provided, and licenses into the wheel. Successful external builds are cached under `build/third_party/` and reused when their build fingerprint and output checksums match.

## Options and incremental builds

| Option | Default | Effect |
| --- | --- | --- |
| `--arch-version 2201` or `3510` | Required for builds and plans | Select the target architecture. |
| `--ops all` or `--ops ID[,ID...]` | `all` | Select supported repository native operators. Use distinct IDs. Unknown IDs, unsupported targets and mixing `all` with IDs fail a build. |
| `--artifact wheel` or `run` | `wheel` | Choose the Python package or native installer. |
| `-j N`, `--jobs N` | `16` | Limit parallel compilation to a positive job count. |
| `--third-party NAME[,NAME...]` | All matching profiles | Select distinct profile names for a wheel. Independent of `--ops`. |
| `--without-third-party` | Off | Skip external libraries. Mutually exclusive with `--third-party`. |
| `--plan` | Off | Print the third-party plan as JSON and exit before cloning or compiling. Native selection is resolved by CMake during an actual build. |
| `--cann-version X.Y.Z` | Installed toolkit version | Override profile lookup for `--plan` only. |
| `--make-clean` | Off | Alone, clear intermediates and exit. With build arguments, clear intermediates and rebuild. |
| `-h`, `--help` | Off | Show the CLI options without an SDK or target architecture. |

With the same configuration, the native and Torch steps reuse their CMake build trees in `build/cann` and `build/torch`. Each wheel build recreates `build/wheel` and stages the package again. If the architecture, native selection, toolkit location, or Python/Torch environment changes, add `--make-clean`. This removes all three directories and preserves `build/third_party`. Each build removes previous `output/sgl_kernel_npu-*.whl` or `output/sgl_kernel_npu-*.run` files of the requested artifact type. Copy artifacts you want to keep before rebuilding. Run builds sequentially in one checkout because the build entries share directories.
