# Build and install sgl-kernel-npu

[中文](build_zh.md) · [Repository home](../README.md)

Use the [repository-root `setup.py`](../setup.py) to build the `sgl-kernel-npu` Python wheel or a native `.run` installer. Choose a wheel to call operators through Python or Torch. Choose `.run` to install the selected native resources, for example to call a CANN operator directly through ACLNN. The build writes the final path after `ARTIFACT:`.

**Deprecated kernel packaging.** `bash build.sh -a kernels` builds the legacy `sgl-kernel-npu` wheel. Running `bash build.sh` without arguments selects `all`. On arch 2201 this builds the legacy wheel alongside the independent packages. Arch 3510 does not support `all`. Installing the legacy wheel replaces the current `sgl-kernel-npu` installation in the same Python environment. Use the repository-root `setup.py` for new operators. The legacy build still includes `catlass_matmul_basic` when `BUILD_CATLASS_MODULE=ON`.

## Build a wheel

Start in the repository root on Linux. Initialize the CANN development toolkit installed on your build host. The example uses one common installation path. You need CMake 3.20 or newer and a C++17 compiler. For a wheel, use a Python environment with matching PyTorch and `torch_npu`, Python development headers, `setuptools` and `wheel`. The [release workflow](../.github/workflows/build_and_release.yml) shows the project's build environment and dependency setup.

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python3 setup.py --arch-version 2201
python3 -m pip install --force-reinstall --no-deps output/sgl_kernel_npu-*.whl
```

`2201` and `3510` are explicit build targets. Choose the architecture of the machine that will run the wheel. By default, the command builds all registered native operators that declare support for that architecture and bundles the applicable third-party profiles. The first build of an external dependency needs access to its source repository. Wheel installation with `--no-deps` uses the matching packages already installed in the Python environment.

| Build argument | API documentation | Repository AI Core compiler targets | Third-party compiler target |
| --- | --- | --- | --- |
| `--arch-version 2201` | `arch22` | `ascend910b`, `ascend910_93` | `ascend910_93` |
| `--arch-version 3510` | `arch35` | `ascend950` | `ascend950` |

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

## Native installer

This builds and installs an AI Core operator into a local directory. Run `set_env.bash` in the shell that will use the installed CANN resources.

```bash
python3 setup.py --make-clean --arch-version 2201 \
  --ops apply_token_bitmask --artifact run
mkdir -p "$PWD/installed"
bash output/sgl_kernel_npu-2201-custom.run --install-path="$PWD/installed"
source "$PWD/installed/vendors/sgl_kernel_npu/bin/set_env.bash"
```

A `.run` contains the selected repository-built native artifacts. AI Core and AICPU selections supply CANN resources. HOST and CCE selections supply static archives that the wheel build links with the Torch adapters into `libsgl_kernel_npu.so`. When installing a package with no AI Core selection (including HOST-only or CCE-only), pass `--force` to the installer. These packages omit the AI Core tiling library. The [native build](../python/sgl_kernel_npu/build_tools/cann.py) uses this flag and then checks the files for the actual selection. A CANN-only `.run` can be built without Torch. A `.run` selecting a HOST implementation also needs PyTorch, `torch_npu` and the Python development headers.

### AICPU

For AICPU operators, the CANN development installation must include its HCC cross-compiler, AICPU headers and static libraries. With the CANN 9.2.0 toolkit, the following builds an AICPU-only installer. This example uses a separate installation directory.

```bash
python3 setup.py --make-clean --arch-version 2201 --ops add_example --artifact run
mkdir -p "$PWD/installed-aicpu"
bash output/sgl_kernel_npu-2201-custom.run --install-path="$PWD/installed-aicpu" --force
```

For a Python wheel instead, use `--artifact wheel --without-third-party` and install it with the pip command above. With the matching NPU, check the [AddExample API](api/en/operators/examples/add_example.md) through its accuracy test.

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
