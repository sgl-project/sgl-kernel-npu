# sgl_kernel_npu Python package

This directory holds the Python sources for the `sgl-kernel-npu` distribution. To build a wheel from a checkout, run [`setup.py` at the repository root](../../setup.py). Commands and prerequisites are in the [build guide](../../docs/build.md) and [中文构建指南](../../docs/build_zh.md).

## Public operators

With the wheel installed on a matching NPU, import the function from its domain. For example, the sampler exposes an in-place operator that masks logits before sampling. You can inspect its registered implementation names in Python.

```python
from sgl_kernel_npu.operators import list_impls
from sgl_kernel_npu.operators.sampler import apply_token_bitmask

print(list_impls(apply_token_bitmask))  # ['ascendc', 'auto', 'torch_native']
```

For this operator, `auto` calls the native `ascendc` binding. Calling it requires a wheel that includes `apply_token_bitmask`; selecting `torch_native` runs the independent PyTorch implementation. The [English](../../docs/api/en/operators/sampler/apply_token_bitmask.md) and [中文](../../docs/api/zh/operators/sampler/apply_token_bitmask.md) API pages include a runnable example with input tensors.

## Source layout

| Directory | What belongs here |
| --- | --- |
| [sgl_kernel_npu/operators](sgl_kernel_npu/operators) | Public functions, backend registration and exports by domain. Start here to find how an `impl` name is resolved. |
| [sgl_kernel_npu/implementation](sgl_kernel_npu/implementation) | Backend implementations and their wrappers, including Triton and `torch_native`. Native CANN and host C++ implementations live in [csrc](../../csrc). |
| [target_providers](target_providers) | Architecture-specific Python modules. The build copies the chosen provider into the installed package under its public import path, such as `sgl_kernel_npu.norm.gemma_rmsnorm`. |
| [build_tools](build_tools) | Helpers used by the root build to compile native operators, resolve third-party dependencies and assemble the wheel. |

## Build references

<a id="refactor-builds"></a>
<a id="build-cann-and-host-c-operators"></a>
<a id="command-line-options"></a>
<a id="third-party-dependencies"></a>
<a id="incremental-builds-and-cleanup"></a>
<a id="installation-and-public-api"></a>

- [Build options and cleanup](../../docs/build.md#options-and-incremental-builds), [third-party selection](../../docs/build.md#third-party-libraries) and [wheel installation](../../docs/build.md#build-a-wheel).
- <a id="building-and-installing-aicpu-operators"></a>[AICPU build and installation](../../docs/build.md#aicpu).
- <a id="cann-and-host-c-operator-declarations"></a>[CMake declarations and architecture variants for `csrc` operators](../../docs/developer_guide/csrc_operator_cmake.md).

For operators already registered with the root build, `python3 setup.py --arch-version 2201` (or `3510`) replaces the historical `bash build.sh -a kernels` packaging command. The nested [setup.py](setup.py) belongs to that older flow. Kernel IDs for the root build come from its [registered domains](../../csrc/cmake/domains.cmake). For example, the optional [CATLASS direct binding](../../csrc/catlass/README.md) for `catlass_matmul_basic` still belongs to the [legacy CMake configuration](../../cmake/legacy_kernels.cmake). Both produce the same Python distribution name, so installing another wheel replaces the previous selection.
