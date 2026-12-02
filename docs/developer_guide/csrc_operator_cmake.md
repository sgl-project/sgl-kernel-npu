# CMake build declarations for `csrc` operators

[中文](csrc_operator_cmake_zh.md)

This reference covers native operators under `csrc/` that the repository-root `setup.py --ops` can build. The build reads `sgl_register_operator()` declarations from registered domains and selects sources by operator ID and target architecture. DeepEP and the standalone `attentions` plugin use separate build targets. The legacy `build.sh -a kernels` target builds implementations listed only in `cmake/legacy_kernels.cmake`.

SGLang can also call operators supplied by its CANN runtime. For example, building an arch 2201 wheel with `--ops layer_norm` compiles this repository's host C++ wrapper and Torch adapter. At runtime the wrapper calls `aclnnLayerNormWithImplMode` provided by CANN. External operator libraries bundled in the wheel are selected separately through `--third-party` profiles. [LayerNorm wrapper](../../csrc/norm/layer_norm/layer_norm.cpp) · [Third-party libraries](../build.md#third-party-libraries)

For a first operator, follow the [ELU tutorial](ascendc_operator_tutorial.md) from source to a Python call. For wheel and native installer commands, see the [build guide](../build.md).

## Register an operator ID for `--ops`

Call `sgl_register_operator()` once for each operator ID. The repository lists its native build domains explicitly in `csrc/cmake/domains.cmake`. In a domain that calls `sgl_discover_operators()`, put the declaration in `csrc/<domain>/<operator>/CMakeLists.txt`. CMake reads declarations from the direct children of that domain. A domain may also declare several IDs together, as `data_move` does for its shared adapter. [Domain discovery](../../csrc/cmake/domains.cmake) · [Shared adapter example](../../csrc/data_move/CMakeLists.txt)

Choose `EXECUTION_UNIT` according to the implementation.

| Execution unit | Build inputs | Working declaration |
| --- | --- | --- |
| `AICORE` | A CANN operator definition (OpDef), host tiling code that prepares the device launch, and one device kernel entry per selected architecture | [Combined host file](../../csrc/sampler/apply_token_bitmask/CMakeLists.txt) |
| `AICPU` | One or more CpuKernel sources and a registration JSON for packaging. The example supplies a handwritten ACLNN host interface. | [AddExample](../../csrc/examples/add_example/CMakeLists.txt) |
| `HOST` | Host C++ sources and a Torch adapter. A shared source or adapter can guard per-operator code with `SGL_CPP_<UPPERCASE_ID>`. | [Layer norm](../../csrc/norm/layer_norm/CMakeLists.txt) |
| `CCE` | Device code compiled with `bisheng`, a Torch adapter and optional host C++ dispatch sources. The current device compiler mapping covers arch 3510. | [Causal convolution](../../csrc/cce/causal_conv1d/CMakeLists.txt) |

For a single AI Core implementation shared by two architectures, the following complete declaration uses one host file for three roles. The OpDef gives CANN the operator interface, inference computes output shapes and types, and tiling prepares work assignments for the kernel. Separate files can implement each role when needed. [Token bitmask declaration](../../csrc/sampler/apply_token_bitmask/CMakeLists.txt)

```cmake
sgl_register_operator(
    ID apply_token_bitmask
    EXECUTION_UNIT AICORE
    CANN_OP_TYPE SglApplyTokenBitMask
    TORCH_ADAPTER torch_adapter.cpp
    SUPPORTED_ARCHS 2201 3510
    OPDEF_SOURCES op_host/apply_token_bitmask.cpp
    INFER_SOURCES op_host/apply_token_bitmask.cpp
    TILING_SOURCES op_host/apply_token_bitmask.cpp
    KERNEL_SOURCES op_kernel/apply_token_bitmask.cpp
)
```

## Field reference

“Common” refers to `sgl_register_operator()`. “Variant” refers to `sgl_register_operator_variant()`, called after its common declaration. [Declaration parser and resolver](../../csrc/cmake/operators.cmake)

| Field | Where to set it | Meaning and requirements |
| --- | --- | --- |
| `ID` | Common and variant | Case-sensitive identifier used by `--ops`. Use a letter first, followed by letters, digits or underscores. Lowercase snake case is conventional. The selector reserves `all` and `ALL`. |
| `SUPPORTED_ARCHS` | Common | One or both of `2201` and `3510`, each listed once. The default selection includes registered operators that declare the requested architecture. An explicitly requested unsupported ID fails. |
| `ARCH` | Variant | A single architecture listed in `SUPPORTED_ARCHS`. |
| `EXECUTION_UNIT` | Common | One of the four execution units above. |
| `TORCH_ADAPTER` | Common | Source registering the Torch binding. Required in every `HOST` and `CCE` declaration. Required for each selected `AICORE` or `AICPU` operator when building a wheel. Optional when building only a native `.run` installer for those operators. |
| `CANN_OP_TYPE` | Common | Required for `AICORE` and `AICPU`. Matches the OpDef or CpuKernel registration. Uses the same letter, digit and underscore syntax as `ID`. The type and its generated API aliases must be unique. |
| `OPDEF_SOURCES` | Common | Operator definitions passed to CANN's interface generator. Required for `AICORE`, optional for `AICPU`. |
| `INFER_SOURCES` | Common and variant | Optional handwritten shape and type inference compiled into the graph library. |
| `ACLNN_SOURCES`, `ACLNN_HEADERS` | Common | Optional handwritten ACLNN implementations and public headers. The build compiles these alongside generated interfaces and installs the headers under `op_api/include/`. |
| `AICPU_JSON` | Common | Registration file for a packaged `AICPU` operator. Its entry must match the declared `CANN_OP_TYPE` and name the packaged device library in `opInfo.kernelSo`. |
| `TILING_SOURCES` | Common and variant | Host tiling sources. Every selected `AICORE` architecture needs a nonempty resolved list. |
| `TILING_INCLUDE_DIRECTORIES`, `TILING_COMPILE_DEFINITIONS` | Common and variant | Private include directories and macros for AI Core tiling sources. |
| `KERNEL_SOURCES` | Common and variant | Exactly one resolved device entry for `AICORE`. One or more device sources for `AICPU`. |
| `KERNEL_INCLUDE_DIRECTORIES`, `KERNEL_COMPILE_DEFINITIONS`, `KERNEL_COMPILE_OPTIONS` | Common and variant | Private include directories, macros and compiler options for the CANN kernel. |
| `CPP_SOURCES` | Common and variant | Host-side C++ sources for `HOST` or `CCE`. Required in the common `HOST` declaration and after resolution. Optional for `CCE`. |

`HOST` and `CCE` accept the common identity, architecture, Torch adapter and C++ source fields. CCE device inputs have a separate declaration described below. Source and include paths are literal paths, absolute or relative to the declaring file. Selected files and directories must exist. Write macros as `NAME` or `NAME=value`.

## Architecture variants

Register at most one `sgl_register_operator_variant()` per ID and architecture. For example, `chunk_gated_delta_rule` declares its OpDef, inference, tiling and Torch adapter once. Two variants supply its kernel entries. Both inherit all common host sources. [Complete chunk_gated_delta_rule declaration](../../csrc/attention/chunk_gated_delta_rule/CMakeLists.txt)

```cmake
sgl_register_operator_variant(
    ID chunk_gated_delta_rule ARCH 2201
    KERNEL_SOURCES op_kernel/chunk_gated_delta_rule_arch22.cpp
)
sgl_register_operator_variant(
    ID chunk_gated_delta_rule ARCH 3510
    KERNEL_SOURCES op_kernel/chunk_gated_delta_rule_arch35.cpp
)
```

| How the variant specifies a field | Result for that architecture |
| --- | --- |
| Field omitted | Inherits the full common value. |
| Field followed by one or more values | Replaces the entire list. Repeat any common files, macros or flags the architecture still needs. |
| `FIELD ""` | Clears an optional field. The resolved declaration must still satisfy its execution unit's required fields. |
| Bare field name | Fails configuration because the field has no value argument. |

A variant can replace `MODE=1` with `MODE=2`. Within a resolved macro list, conflicting definitions of the same name fail. CMake removes duplicate sources, include directories and identical macros. Kernel options retain their order and repeated tokens. Repeating a field keyword in a common or variant declaration fails, as does registering the same ID twice. Clearing private settings leaves target-wide settings in effect. Clearing `INFER_SOURCES` omits handwritten inference for that architecture. The graph library still compiles the generated `op_proto.cc` when one exists.

## Combined host sources and code generation

CANN's `npu_op_code_gen()` compiles each complete source listed in `OPDEF_SOURCES` with the shared code-generation settings. If a single file defines both `OP_ADD` and `SetTiling`, list that file in both `OPDEF_SOURCES` and `TILING_SOURCES`. Include it in `INFER_SOURCES` when it also implements shape or type inference. Keep the entire file compilable with the code generator's include paths and macros. Operator-private tiling settings apply when compiling the tiling target. The generated `sgl_operator_config.h` is available to the code generator, tiling and graph targets. [Repository CMake functions for CANN](../../csrc/cmake/cann_ops.cmake)

The code-generation cache tracks `.h` and `.hpp` files beneath the OpDef source directories. For a combined host file, it also tracks those headers beneath the selected kernel source directories. Use a clean build when a code-generation input outside those paths changes. [Build and cleanup options](../build.md)

## Direct-launch CCE kernels

Register the CCE operator first. Each `sgl_register_cce_kernel()` call then compiles one `.cce` file for the given `ID` and `ARCH`. Give each compilation a distinct `VARIANT` name within that ID and architecture. This supports compiling one file several times with different `COMPILE_DEFINITIONS`. Selected variants are linked into the same CCE archive. [CCE compiler rules](../../csrc/cmake/cce_kernels.cmake) · [Multi-variant sparse attention example](../../csrc/cce/sparse_flash_attention/CMakeLists.txt)

```cmake
sgl_register_operator(
    ID cce_causal_conv1d
    EXECUTION_UNIT CCE
    SUPPORTED_ARCHS 3510
    TORCH_ADAPTER torch_adapter.cpp
)
sgl_register_cce_kernel(
    ID cce_causal_conv1d
    ARCH 3510
    VARIANT default
    SOURCE op_kernel/causal_conv1d.cce
)
```
