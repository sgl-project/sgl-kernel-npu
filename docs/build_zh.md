# 构建和安装 sgl-kernel-npu

[English](build.md) · [仓库首页](../README_zh.md)

从[仓库根目录的 `setup.py`](../setup.py) 构建 `sgl-kernel-npu`。通过 Python 或 Torch 调用算子时选择 wheel。需要安装原生产物时选择 `.run`，例如 C++ 应用可以用它部署直接通过 ACLNN 调用的 CANN 算子。构建结束后，终端的 `ARTIFACT:` 一行会打印最终文件的路径。

**旧 kernel 打包方式已弃用。** `bash build.sh -a kernels` 构建旧版 `sgl-kernel-npu` wheel。不带参数运行 `bash build.sh` 默认选择 `all`。该目标在 arch 2201 上会同时构建旧 wheel 和独立包，arch 3510 不支持该目标。在同一 Python 环境安装旧 wheel 会替换已安装的现行 `sgl-kernel-npu` 包。开发新算子请使用仓库根目录的 `setup.py`。旧构建在启用 `BUILD_CATLASS_MODULE=ON` 时仍会编入 `catlass_matmul_basic`。

## 构建 wheel

在 Linux 上进入仓库根目录，加载本机安装的 CANN 开发工具包。以下命令使用一种常见的安装路径，请按实际位置调整。构建需要 CMake 3.20 或更高版本。PyTorch 低于 2.14 时，Host 编译器须支持 C++17。PyTorch 2.14 或更新版本需要支持 C++20 的 Host 编译器。构建 wheel 时，当前 Python 环境还需要配套的 PyTorch、`torch_npu`、Python 开发头文件、`setuptools` 和 `wheel`。项目使用的镜像与依赖安装步骤见[发布工作流](../.github/workflows/build_and_release.yml)。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python3 setup.py --arch-version 2201
python3 -m pip install --force-reinstall --no-deps output/sgl_kernel_npu-*.whl
```

`2201` 和 `3510` 是构建目标，请按**运行 wheel 的机器**选择。默认构建所有声明支持该架构的仓内原生算子，并把适用的第三方算子库装入 wheel。首次构建第三方依赖时需要能访问其源码仓库。上述 pip 命令使用 `--no-deps`，沿用当前环境中已装好的配套依赖。

| 构建参数 | API 文档代号 |
| --- | --- |
| `--arch-version 2201` | `arch22` |
| `--arch-version 3510` | `arch35` |

### 只构建所需算子

例如，开发 `apply_token_bitmask` 时可以只编译这个算子，并跳过第三方库。在同一工作目录切换目标架构或原生算子集合时，加上 `--make-clean`。

```bash
python3 setup.py --make-clean --arch-version 2201 \
  --ops apply_token_bitmask --without-third-party
python3 -m pip install --force-reinstall --no-deps output/sgl_kernel_npu-*.whl
```

`--ops` 选择本仓库 `csrc/` 下登记的算子 ID。详见[`csrc` 算子的 CMake 声明](developer_guide/csrc_operator_cmake_zh.md)。可选的执行单元有 AI Core、AICPU、Host C++ 和直接启动内核的 CCE。比如 `--ops apply_token_bitmask,add_example,transfer_mamba_state` 会各选一个 AI Core、AICPU 和 Host C++ 算子。部分声明还会带入依赖的算子。arch 3510 的 CCE 内核使用工具包中的 `bisheng` 编译。wheel 中会包含 Python 接口、Python 实现源码和目标架构对应的 Python 模块，`--ops` 控制原生编译范围。若要调用某个编译实现，对应原生代码必须已打入 wheel。

### 从 attentions 插件迁移

使用 `--arch-version 2201 --ops all` 时，主 wheel 包含原 `attentions` 插件五个算子的原生实现。可从 `sgl_kernel_npu.operators.attention` 或 `sgl_kernel_npu.operators.norm` 导入公开函数。按需构建时，将下表中的 ID 传给 `--ops`。这五个原生实现仅支持 arch 2201。

| `torch.ops.attentions` 中的旧名称 | `sgl_kernel_npu.operators` 下的公开接口 | 构建 ID |
| --- | --- | --- |
| `la` | [`attention.la`](api/zh/operators/attention/laser_attention.md) | `laser_attention` |
| `ada_block_sparse_attention` | [`attention.ada_block_sparse_attention`](api/zh/operators/attention/ada_block_sparse_attention.md) | `ada_block_sparse_attention` |
| `sparse_block_estimate` | [`attention.sparse_block_estimate`](api/zh/operators/attention/sparse_block_estimate.md) | `sparse_block_estimate` |
| `rainfusionattention` | [`attention.rain_fusion_attention`](api/zh/operators/attention/rain_fusion_attention.md) | `rain_fusion_attention` |
| `layernorm` | [`norm.layer_norm`](api/zh/operators/norm/layer_norm.md) | `layer_norm` |

前三个 ID 选择 AI Core 算子，后两个选择调用 CANN 内置 ACLNN 算子的 Host 适配。

仍需导入 `attentions` 并调用 `torch.ops.attentions.*` 的应用使用独立插件 wheel。[发布工作流](../.github/workflows/build_and_release.yml)仍通过 `bash build.sh -a attentions` 构建该插件。

### 检查安装并运行测试

在同一个 Python 环境启动新进程。以下命令读取**已安装 wheel** 的构建清单，其中列有架构、实际选入的原生算子 ID 和随包交付的第三方依赖。

```bash
python3 -c 'from importlib.metadata import distribution; print(distribution("sgl-kernel-npu").locate_file("sgl_kernel_npu/_build_manifest.json").read_text())'
```

在装有本次 wheel、配套 PyTorch、`torch_npu` 和 `pytest` 的环境中，使用目标架构的 NPU 运行上例算子的公开 API 测试，将 `ascendc` 与 `torch_native` 对照。核对 pytest 汇总中的通过数与跳过原因。缺少 PyTorch 或 `torch_npu`、没有可用 NPU 或设备代际不受待测实现支持，都可能导致跳过用例。

```bash
python3 -m pytest tests/python/operators/sampler/test_apply_token_bitmask.py \
  --impl ascendc --impl-ref torch_native --skip-acc-check=false --enable-perf=false -ra
```

wheel 文件名的构建标签包括架构、`all` 或 `custom`、实际原生算子集合的哈希；捆绑第三方库时还会加上依赖指纹。各个 wheel 的发行包名称相同，安装新的子集会替换之前的子集。更换后重新启动 Python，加载新包里的动态库。各算子支持的 `impl` 名称见 [API 索引](api/zh/API_list.md)。

## DeepSeek V4.1 的 A5 运行时依赖

在昇腾 950（A5，`arch35`）上，SGLang 运行下表中的 DeepSeek V4.1 算子时会直接导入相应的 Python 包。使用 `--arch-version 3510` 构建 `sgl-kernel-npu` 不会安装这些独立的 wheel。

[SGLang NPU Dockerfile](https://github.com/sgl-project/sglang/blob/234fce5648a79a34d839a834a40f88d31747ddfc/docker/npu.Dockerfile#L163-L177) 在 Linux AArch64 环境中安装以下四个 wheel。默认的 CANN 9.2.0 构建使用 CPython 3.12、`torch==2.13.0`、`torch_npu==2.13.0`、`triton-ascend==3.6.0.post3`、`apache-tvm-ffi==0.1.12` 和 `tilelang==0.1.15`。

| SGLang 算子路径 | AArch64 发行包及版本 | Python 导入名 |
| --- | --- | --- |
| FlashMLA 稀疏 prefill 和 decode | `flash_mla==1.0.0+d19c68a` | `flash_mla` |
| TileKernels 的 Engram 和 mHC | `tile_kernels==2.2.0` | `tile_kernels.engram`、`tile_kernels.mhc` |
| MegaMoE、MegaGate 和 MegaMHC | `sgl-deepgemm-ascend==0.1.6+sgl.e6f54c1d3b4e.torch2.13.0.cann92.nosyrk` | `deep_gemm` |
| 索引器使用 DeepSelect 选取 top-k | `deep_select==1.1.0+e90f113.20261222.63804` | `deep_select.interface` |

`cann92.nosyrk` 共用版在 CANN 9.2.0 和 9.3.0.P250 上都提供三个 Mega 算子。由于 CANN 9.2.0 缺少 `aclnnGemmSyrk`，共用版省去了 `batched_syrk`。AArch64 镜像 `quay.io/ascend/sglang:cann9.3.0.P250-950-20261224.post1` 预装了 `torch_npu==2.13.0.post1` 和 `sgl-deepgemm-ascend==0.1.6+sgl.c9e670fb7ff9.torch2.13.0.full`。在 P250 上需要 `batched_syrk` 时，请保留该完整版。其余三个 wheel 与上表一致。

独立的 `deep_gemm_pod` 包缺少 MegaGate。`deep-gemm` 和 `sgl-deepgemm-ascend` 都提供 `deep_gemm` 模块，请避免在同一环境中混装。

先检查镜像中的预装包。以下命令只检查导入并打印版本，不运行算子。如果索引器未使用 DeepSelect，可省略对应的导入和版本查询。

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

如果缺少所需的包，请先在新环境中准备好上面列出的 Python 依赖。离线安装时，复制[固定版本的社区安装包](https://github.com/vstone-w/sglang-cann93-p250-wheels/tree/5e443a5a9e7f7c0e86cb13e2bbdca7f402aeac79)中的 `install.sh`、`install.py` 和完整的 `wheels/` 目录。在安装包根目录执行以下命令。脚本自动识别 28 或 32 个 Cube 核，读取 [wheels/README.md 中的 SHA-256 清单](https://github.com/vstone-w/sglang-cann93-p250-wheels/blob/5e443a5a9e7f7c0e86cb13e2bbdca7f402aeac79/wheels/README.md#sha-256)校验四个 wheel，再以 `--no-deps --force-reinstall` 方式安装。安装后请重复导入检查。

```bash
bash install.sh
```

## 可选 TileLang 后端（`arch35` 与 `arch22`）

`sgl_kernel_npu/implementation/tilelang/` 下的 TileLang 算子为**纯 Python 运行时 JIT 可选后端**，不向 `setup.py` 引入硬依赖，也不改动 CMake/C++ 构建流程。算子发现阶段通过 `sgl_kernel_npu.operators.utils.tilelang_utils` 做无 `import` 副作用的环境探测；当环境未安装 TileLang 或工具链不满足时，自动回退到 `triton` 或 `torch_native`：

| 架构 | TileLang 后端 | 上游仓库 | 运行时工具链要求 | 探测函数 |
| --- | --- | --- | --- | --- |
| `arch35`（Ascend 950） | `SimdVF` / `MixedKernel`（`ascendc`） | [`tile-ai/tilelang-ascend`](https://github.com/tile-ai/tilelang-ascend)（CANN 9.2+，如 `tilelang 0.1.16`） | `tilelang/ascend/language/simd.py`、`bisheng`、`ld.lld`、`c_api/asc_simd.h` | `tilelang_available()` |
| `arch22`（Ascend 910B / A2 / A3） | `NPUIR`（`target="npuir"`） | [`tile-ai/tilelang-mlir-ascend`](https://github.com/tile-ai/tilelang-mlir-ascend)（AscendNPU IR） | `tilelang/language/customize_npuir.py`、`bishengir-compile` | `tilelang_npuir_available()` |

- 运行时设置 `SGL_NPU_DISABLE_TILELANG=1` 可全局关闭所有 TileLang 后端调度。
- CI 或本地测试可通过环境变量 `TILELANG_ASCEND_WHL=/path/or/url/to/tilelang.whl` 传给 `scripts/prepare_kernel_tests.sh` 安装（或在已预装 TileLang 的 runner 镜像中自动识别）。

## 生成原生安装包

使用 `--artifact run` 可构建独立的原生安装包。安装器的 `--install-path` 参数指定安装目录。在调用算子的 shell 中加载该目录下的 `vendors/sgl_kernel_npu/bin/set_env.bash`，即可使用安装的资源。

`.run` 包含选中的仓内原生产物。AI Core 和 AICPU 交付 CANN 资源。HOST 和 CCE 交付各自的静态库，构建 wheel 时再将它们和 Torch adapter 链接成 `libsgl_kernel_npu.so`。手动安装不含 AI Core 的包（含纯 HOST、纯 CCE）时，要给安装器加上 `--force`，因为这类包没有 AI Core 的 Tiling 库。[原生构建程序](../python/sgl_kernel_npu/build_tools/cann.py)也按此条件传参，随后按实际选择校验已安装文件。只包含 CANN 算子时，构建 `.run` 无需 Torch。若选入 HOST 实现，构建 `.run` 也需要 PyTorch、`torch_npu` 和 Python 开发头文件。

## AICPU

选择 AICPU 算子时，CANN 开发工具包需要包含 HCC 交叉编译器、AICPU 开发头文件和静态库。下面使用 CANN 9.2.0 构建并安装包含 `add_example` 的 arch 2201 wheel。

```bash
python3 setup.py --make-clean --arch-version 2201 --ops add_example \
  --artifact wheel --without-third-party
python3 -m pip install --force-reinstall --no-deps output/sgl_kernel_npu-*.whl
```

在对应 NPU 上运行 [AddExample 公开接口](api/zh/operators/examples/add_example.md)的精度测试。

```bash
python3 -m pytest tests/python/operators/examples/test_add_example.py \
  --impl aicpu --impl-ref torch_native --skip-acc-check=false --enable-perf=false -ra
```

## 第三方算子库

构建 wheel 时，程序按实际安装的 CANN 版本在 [`third_party/profiles`](../third_party/profiles) 下查找 JSON 配置文件。每份配置指定上游仓库、提交版本、构建命令和各架构的算子。`--third-party` 接受去掉 `.json` 后缀的文件名。下面预览 CANN 9.2.0、arch 3510 对应的 `ops_transformer` 构建命令，无需安装工具包或 NPU，也不会下载源码或编译。

```bash
python3 setup.py --arch-version 3510 --third-party ops_transformer \
  --plan --cann-version 9.2.0
```

实际构建时先加载 CANN 9.2.0 环境。以下命令编译一个仓内算子，并打包该第三方配置。单份配置可以展开为多次构建；某份配置提供的绑定也可能调用另一份配置提供的 CANN 资源。显式选择子集时要包含目标 API 依赖的全部配置。

```bash
python3 setup.py --make-clean --arch-version 3510 \
  --ops apply_token_bitmask --third-party ops_transformer -j 8
```

使用默认选项时，如果 CANN 版本没有对应配置，程序会跳过第三方构建。某份配置在目标架构没有算子时，也会跳过该库。显式指定不存在的配置名会报错。构建会把第三方 CANN 资源、配置所提供的 Python 绑定和许可证装入同一个 wheel。成功构建后，第三方产物会缓存在 `build/third_party/`，构建指纹和产物校验值匹配时可复用。

## 命令选项与增量构建

| 选项 | 默认值 | 用途 |
| --- | --- | --- |
| `--arch-version 2201` 或 `3510` | 实际构建和预览时必填 | 指定目标架构。 |
| `--ops all` 或 `--ops ID[,ID...]` | `all` | 选择当前架构支持的仓内原生算子。构建会拒绝未知、重复、不支持的 ID 以及 `all` 和具体 ID 混用。 |
| `--artifact wheel` 或 `run` | `wheel` | 生成 Python wheel 或原生安装包。 |
| `-j N`、`--jobs N` | `16` | 编译并行度，取正整数。 |
| `--third-party NAME[,NAME...]` | 所有匹配的配置 | 为 wheel 选择第三方配置文件名，名称不能重复。与 `--ops` 独立。 |
| `--without-third-party` | 关闭 | 跳过第三方库，与 `--third-party` 互斥。 |
| `--plan` | 关闭 | 输出第三方构建计划 JSON 后退出，省去下载和编译。仓内原生算子的最终选择由 CMake 在实际构建时解析。 |
| `--cann-version X.Y.Z` | 已安装工具包的版本 | 仅在 `--plan` 中覆盖查找配置所用的版本。 |
| `--make-clean` | 关闭 | 单独使用会清理中间产物后退出，与构建参数合用时先清理再构建。 |
| `-h`、`--help` | 关闭 | 打印命令帮助，无需指定架构或安装工具包。 |

配置相同的情况下，原生算子和 Torch 编译步骤会复用 `build/cann` 和 `build/torch` 中的 CMake 构建目录。每次构建 wheel 都会重建 `build/wheel` 并重新整理待打包文件。切换架构、原生算子集合、CANN 工具包位置或 Python/Torch 环境时，加上 `--make-clean`。它会清理这三个目录，并保留 `build/third_party`。重新构建时，程序会先移除 `output/` 下同类的旧 `sgl_kernel_npu-*.whl` 或 `sgl_kernel_npu-*.run`；需保留的产物请事先另存。不同构建入口共享部分目录，同一工作目录内请依次构建。
