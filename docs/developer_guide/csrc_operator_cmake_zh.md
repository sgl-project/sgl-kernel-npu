# `csrc` 算子的 CMake 构建声明

[English](csrc_operator_cmake.md)

本文面向接入根目录 `setup.py --ops` 的 `csrc/` 原生算子。构建系统从已登记的领域（domain）读取 `sgl_register_operator()` 声明，再按算子 ID 和目标架构选择源码。DeepEP 和独立的 `attentions` 插件有各自的构建入口。只列在 `cmake/legacy_kernels.cmake` 中的旧实现仍由 `build.sh -a kernels` 构建。

SGLang 也可以调用运行环境中 CANN 已提供的算子。例如，在 arch 2201 上选择 `--ops layer_norm` 构建 wheel 时，本仓库编译的是 Host C++ 封装和 Torch 适配代码，封装在运行时调用 CANN 提供的 `aclnnLayerNormWithImplMode`。需要随 wheel 打包的第三方算子库由 `--third-party` 和对应的 profile 单独选择。[LayerNorm 封装源码](../../csrc/norm/layer_norm/layer_norm.cpp) · [第三方算子库](../build_zh.md#第三方算子库)

首次接入算子可跟随 [ELU 教程](ascendc_operator_tutorial_zh.md)从源码走到 Python 调用。构建 wheel 或原生安装包的命令见[构建与安装指南](../build_zh.md)。

## 登记供 `--ops` 选择的算子 ID

每个算子 ID 调用一次 `sgl_register_operator()`。本仓库在 `csrc/cmake/domains.cmake` 中显式列出参与构建的领域目录。若所属领域调用 `sgl_discover_operators()`，请把声明写入 `csrc/<domain>/<operator>/CMakeLists.txt`，CMake 会读取该领域直接子目录中的声明。领域也可以集中声明多个 ID，例如 `data_move` 的多个算子共用一个 Torch 适配文件。[领域发现逻辑](../../csrc/cmake/domains.cmake) · [共享适配文件的声明](../../csrc/data_move/CMakeLists.txt)

按计算实现选择 `EXECUTION_UNIT`。

| 执行单元 | 构建所需输入 | 实际声明 |
| --- | --- | --- |
| `AICORE` | CANN 算子定义（OpDef）、主机侧的 tiling 代码，以及每个所选架构的一个设备内核入口。 | [Token bitmask](../../csrc/sampler/apply_token_bitmask/CMakeLists.txt) |
| `AICPU` | 一个或多个 CpuKernel 源文件，出包还要提供注册 JSON。示例自行实现主机侧 ACLNN 接口。 | [AddExample](../../csrc/examples/add_example/CMakeLists.txt) |
| `HOST` | 主机 C++ 源码和 Torch 适配文件。若多个算子共享源码，可用 `SGL_CPP_<UPPERCASE_ID>` 宏按本次选择编译。 | [Layer norm](../../csrc/norm/layer_norm/CMakeLists.txt) |
| `CCE` | 由 `bisheng` 编译的设备代码、Torch 适配文件，以及可选的主机 C++ 分发代码。当前设备编译规则支持 arch 3510。 | [因果卷积](../../csrc/cce/causal_conv1d/CMakeLists.txt) |

`apply_token_bitmask` 在两个架构上使用同一份 AI Core 实现。以下完整声明把一个主机源文件列入三个字段。OpDef 描述 CANN 接口，推导函数确定输出形状和类型，tiling 为设备内核划分工作。规模较大的算子也可以把这三项职责拆到不同文件。[算子声明](../../csrc/sampler/apply_token_bitmask/CMakeLists.txt)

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

## 声明字段

表中的“公共”指 `sgl_register_operator()`，“变体”指在公共声明之后调用的 `sgl_register_operator_variant()`。[字段解析与校验](../../csrc/cmake/operators.cmake)

| 字段 | 声明位置 | 含义与要求 |
| --- | --- | --- |
| `ID` | 公共、变体 | 供 `--ops` 选择，区分大小写。以字母开头，其余字符可用字母、数字或下划线。惯例为小写单词加下划线。`all` 和 `ALL` 是保留名称。 |
| `SUPPORTED_ARCHS` | 公共 | 可列 `2201`、`3510` 或两者，每个值只写一次。默认选择包含声明支持目标架构的算子。显式指定目标架构不支持的 ID 会报错。 |
| `ARCH` | 变体 | 从 `SUPPORTED_ARCHS` 中选择一个架构。 |
| `EXECUTION_UNIT` | 公共 | 选择上表的一个执行单元。 |
| `TORCH_ADAPTER` | 公共 | 注册 Torch 绑定的源文件。`HOST`、`CCE` 的公共声明必填。为选中的 `AICORE`、`AICPU` 算子构建 wheel 时也必须提供。仅为这些算子构建原生 `.run` 安装包时可省略。 |
| `CANN_OP_TYPE` | 公共 | `AICORE`、`AICPU` 必填。与 OpDef 或 CpuKernel 注册的类型一致，字符规则同 `ID`。类型名及其派生的 API 别名必须唯一。 |
| `OPDEF_SOURCES` | 公共 | 交给 CANN 生成接口的算子定义。`AICORE` 必填，`AICPU` 可选。 |
| `INFER_SOURCES` | 公共、变体 | 可选的手写形状和类型推导源码，编入图原型库。 |
| `ACLNN_SOURCES`、`ACLNN_HEADERS` | 公共 | 可选的手写 ACLNN 实现和公开头文件。手写接口与生成的接口一同构建，头文件安装到 `op_api/include/`。 |
| `AICPU_JSON` | 公共 | AICPU 出包用的注册文件。条目名称匹配 `CANN_OP_TYPE`，`opInfo.kernelSo` 指向随包交付的设备库。 |
| `TILING_SOURCES` | 公共、变体 | 主机侧 tiling 源码。所选的每个 `AICORE` 架构最终都要有非空列表。 |
| `TILING_INCLUDE_DIRECTORIES`、`TILING_COMPILE_DEFINITIONS` | 公共、变体 | AI Core tiling 源码专用的头文件目录和宏。 |
| `KERNEL_SOURCES` | 公共、变体 | 解析变体后，`AICORE` 必须恰有一个设备内核入口，`AICPU` 可以有一个或多个设备源文件。 |
| `KERNEL_INCLUDE_DIRECTORIES`、`KERNEL_COMPILE_DEFINITIONS`、`KERNEL_COMPILE_OPTIONS` | 公共、变体 | CANN 设备内核专用的头文件目录、宏和编译选项。 |
| `CPP_SOURCES` | 公共、变体 | `HOST` 或 `CCE` 的主机 C++ 源码。`HOST` 在公共声明和变体解析后均要求非空，`CCE` 可选。 |

`HOST` 和 `CCE` 接受 ID、执行单元、架构、Torch 适配文件和 C++ 源码字段。CCE 设备输入按下文单独登记。源码和头文件目录使用明确的绝对路径或相对于声明文件的路径，选中的文件和目录必须存在。宏定义写作 `NAME` 或 `NAME=value`。

## 架构变体

每个 ID 对同一架构最多调用一次 `sgl_register_operator_variant()`。例如 `chunk_gated_delta_rule` 把 OpDef、推导、tiling 和 Torch 适配文件写入公共声明。下列两个变体各自提供设备内核入口，同时继承公共主机源码。[完整声明](../../csrc/attention/chunk_gated_delta_rule/CMakeLists.txt)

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

| 变体中字段的写法 | 对目标架构的影响 |
| --- | --- |
| 省略字段 | 继承该字段的完整公共值。 |
| 字段后列出一个或多个值 | 替换整个列表。仍需使用的公共文件、宏和编译选项要再次列出。 |
| `FIELD ""` | 清空可选字段，最终声明仍须满足该执行单元的必填条件。 |
| 只写字段名 | 缺少值，CMake 配置失败。 |

例如变体可用 `MODE=2` 替换公共的 `MODE=1`。同一份最终宏列表里若有同名且取值不同的定义，配置会失败。CMake 会去除重复的源文件、头文件目录和相同的宏定义。内核编译选项保留原有顺序和重复项。一次声明中重复使用字段名，或重复登记同一个算子 ID，都会报错。

清空算子私有设置后，目标的公共编译设置仍然生效。清空 `INFER_SOURCES` 会移除该架构的手写推导代码。若 CANN 生成了 `op_proto.cc`，图原型库仍会编译它。

## 一个主机文件承担多项职责

CANN 的 `npu_op_code_gen()` 使用公共配置编译 `OPDEF_SOURCES` 中的整个源文件。如果一个文件同时包含 `OP_ADD` 和 `SetTiling`，就在 `OPDEF_SOURCES` 和 `TILING_SOURCES` 中都列出它。若还提供形状或类型推导，也列入 `INFER_SOURCES`。整个文件必须能在代码生成阶段的头文件路径和宏设置下编译。算子专用的 tiling 设置在编译 tiling 目标时使用。代码生成、tiling 和图原型库目标均可使用生成的 `sgl_operator_config.h`。[本仓库对接 CANN 的 CMake 函数](../../csrc/cmake/cann_ops.cmake)

代码生成缓存跟踪 OpDef 源码目录及其子目录中的 `.h` 和 `.hpp`。若 OpDef 是上述多职责文件，还会跟踪选中内核源码目录下的相应头文件。更改这些路径以外的代码生成输入后，请执行干净构建。[构建与清理选项](../build_zh.md)

## 直接启动的 CCE 内核

先登记 CCE 算子，再用 `sgl_register_cce_kernel()` 为给定的 `ID` 和 `ARCH` 指定一个 `.cce` 编译输入。同一 ID 和架构下，每次调用使用不同的 `VARIANT` 名称。比如一个源码可以配上不同的 `COMPILE_DEFINITIONS` 多次编译，选中的结果会链接到同一个 CCE 静态库。[CCE 编译规则](../../csrc/cmake/cce_kernels.cmake) · [稀疏注意力多变体示例](../../csrc/cce/sparse_flash_attention/CMakeLists.txt)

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
