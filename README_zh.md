# SGLang-Kernel-NPU

[English](README.md) · [算子 API](docs/api/zh/API_list.md) · [构建指南](docs/build_zh.md) · [贡献指南](docs/developer_guide/contribution_guide_zh.md)

SGLang-Kernel-NPU 为 [SGLang](https://github.com/sgl-project/sglang) 提供 NPU 推理算子，涵盖注意力、混合专家模型路由、归一化和采样等场景。Python 调用方按功能从 `sgl_kernel_npu.operators` 的子模块导入公开算子。各算子的 API 文档说明了参数、支持的架构，以及 `impl="auto"` 默认选用的实现。

## 构建并安装算子 wheel

构建 `sgl-kernel-npu` 使用**仓库根目录的 `setup.py`**。在 Linux 上进入仓库根目录，准备 CANN 开发工具包、CMake 3.20 或更新版本，以及已安装配套 PyTorch 和 `torch_npu` 的 Python 构建环境。PyTorch 低于 2.14 时，Host 编译器须支持 C++17。PyTorch 2.14 或更新版本需要支持 C++20 的 Host 编译器。下例使用常见的 CANN 安装路径，目标为 **arch 2201**。如果 wheel 用于 **arch 3510**，请将构建参数改为 `--arch-version 3510`。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python3 setup.py --arch-version 2201
python3 -m pip install --force-reinstall --no-deps output/sgl_kernel_npu-*.whl
```

默认 wheel 包含 Python 包、已登记且支持目标架构的全部仓内原生算子，以及当前 CANN 版本和架构配置的第三方算子库。开发单个算子时，可以通过 `--ops` 指定要编译的算子 ID。完整依赖、第三方库选择、CANN 独立安装包和公开 API 测试见[构建与安装指南](docs/build_zh.md)。

arch 2201 的默认主 wheel 已包含原 `attentions` 插件的全部五个算子，可从 `sgl_kernel_npu.operators` 调用。仍使用 `torch.ops.attentions.*` 的应用可以继续安装独立插件。见[新旧 API 对照与兼容构建说明](docs/build_zh.md#从-attentions-插件迁移)。

预编译包可从[发布页](https://github.com/sgl-project/sgl-kernel-npu/releases)下载。选择时请核对 NPU、CPU 架构，以及 CANN、PyTorch 和 Python 版本。

**旧 kernel 打包方式已弃用。** `bash build.sh -a kernels` 构建旧版 `sgl-kernel-npu` wheel。不带参数运行 `bash build.sh` 默认选择 `all`。该目标在 arch 2201 上会同时构建旧 wheel 和独立包，arch 3510 不支持该目标。在同一 Python 环境安装旧 wheel 会替换已安装的现行 `sgl-kernel-npu` 包。开发新算子请使用仓库根目录的 `setup.py`。旧构建在启用 `BUILD_CATLASS_MODULE=ON` 时仍会编入 `catlass_matmul_basic`。

### 加快 wheel 构建

默认情况下，`setup.py` 逐个构建第三方库，全部完成后再编译仓内算子。如果 CPU 和内存有余量，可将上面的 `setup.py` 命令换成下面这条。两个并行选项也可以单独使用。

```bash
python3 setup.py --arch-version 2201 -j 16 --third-party-workers 2 --overlap-native
```

- `--third-party-workers 2` 允许最多两个第三方构建任务同时运行。
- `--overlap-native` 让仓内算子和第三方库同时编译。

上例最多同时运行三个构建任务，**每个任务都使用 `-j 16`**。内存有限时，建议省略这两个选项，沿用默认构建顺序。

重复构建时，保留 `build/third_party/` 即可。`setup.py` 会自动复用构建配置匹配且校验通过的第三方产物，每命中一项就打印 `Third-party cache hit`。`--make-clean` 会保留这个目录。

`Publish third-party binaries` 工作流负责维护 OBS 上的第三方预编译包：当推送到 `main` 的改动修改了 `third_party/profiles/` 下的某个 JSON 文件（commit、算子列表、命令或新增单元；仅改注释不算）时，所有会构建该文件所定义单元的 Release 目标都会从源码重新编译这些单元，按 `<name>-<commit>_cann-<X.Y.Z>_<provider>_<machine>.zip` 打包并上传到 `https://sglang.obs.cn-north-4.myhuaweicloud.com/sgl-kernel-npu/`。也可以手动触发该工作流，立即发布全部单元或指定的 profile，无需等待配置变更。修改 profile 或该工作流相关文件的 Pull Request 会以演练（dry run）方式触发它：只构建并把归档作为 artifact 附在运行记录中，不会上传。

GitHub Actions 共享缓存默认关闭。维护者将仓库变量 `KERNEL_THIRD_PARTY_CACHE_ENABLED` 设为 `true` 后，下一次推送到 `main` 时自动生成缓存。更新任务会读回产物、组装并验证 wheel，验证通过后普通 PR 构建和正式发布就能复用。缺失或不兼容的单元会从源码补编。将变量改为 `false` 即可关闭共享。

## 仓库内的其他独立包

以下组件各自生成独立的 wheel，产物位于 `output/`。在仓库根目录执行所需组件对应的命令。

| 包 | 用途 | 构建命令 |
| --- | --- | --- |
| [DeepEP](python/deep_ep/README.md#中文) | 在混合专家模型中跨专家分发、汇集 token。组件指南列出了所需依赖和目标选择方式。 | `bash build.sh -a deepep` |
| [Torch Memory Saver](contrib/torch_memory_saver/README.md) | 在 PyTorch 中按区域释放和恢复 NPU 显存。 | `bash build.sh -a memory-saver` |

DeepEP 的测试条件和结果见[性能表](python/deep_ep/README.md#deepep-ascend-performance)。

## 开发算子

从[贡献指南](docs/developer_guide/contribution_guide_zh.md)了解如何注册公开 API、提供独立参考实现，并通过公开接口测试。[文档索引](docs/README.md)列出了各步骤对应的源码目录，以及一个完整的 ELU 开发实例。整个仓库的迁移进度记录在[重构路线图](https://github.com/sgl-project/sgl-kernel-npu/issues/887)。

也可以在 [DeepWiki](https://deepwiki.com/sgl-project/sgl-kernel-npu) 阅读 AI 根据仓库源码生成的导览。
