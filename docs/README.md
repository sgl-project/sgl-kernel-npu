# SGLang-Kernel-NPU documentation · 文档索引

[Repository home](../README.md) · [仓库首页](../README_zh.md)

| Task / 任务 | English | 中文 |
| --- | --- | --- |
| Build and install the main wheel or a native installer / 构建并安装主包或原生安装包 | [Build guide](build.md) | [构建指南](build_zh.md) |
| Look up a public operator, signature or backend / 按算子查询签名和后端 | [API index](api/en/API_list.md) | [API 索引](api/zh/API_list.md) |
| Add an operator or migrate an existing implementation / 新增算子或迁移已有实现 | [Contribution guide](developer_guide/contribution_guide.md) | [贡献指南](developer_guide/contribution_guide_zh.md) |
| Follow one native operator from kernel to Python / 以 ELU 为例，从内核走到 Python 调用 | [ELU tutorial](developer_guide/ascendc_operator_tutorial.md) | [ELU 开发实例](developer_guide/ascendc_operator_tutorial_zh.md) |
| Declare sources and architecture variants for `csrc` operators / 声明 `csrc` 算子的源码和架构变体 | [CMake declaration reference](developer_guide/csrc_operator_cmake.md) | [CMake 声明参考](developer_guide/csrc_operator_cmake_zh.md) |

## Repository layout · 源码分层

| Source | Responsibility | 职责 |
| --- | --- | --- |
| [operators](../python/sgl_kernel_npu/sgl_kernel_npu/operators) | Public Python APIs grouped by domain. Each operator registers its implementations and dispatches the requested `impl`. | 按功能组织公开 Python 接口，登记并选择该算子的实现。 |
| [implementation](../python/sgl_kernel_npu/sgl_kernel_npu/implementation) | Python backends, including Triton kernels and independent PyTorch implementations. | 存放 Python 后端，例如 Triton 内核和可用于精度对照的独立 PyTorch 实现。 |
| [csrc](../csrc) | Native operators, CANN host and kernel code, and Torch adapters. CMake resolves operator IDs and architecture variants at build time. | 存放原生算子、CANN Host 与 Kernel、Torch 适配代码。算子 ID 和架构变体在构建时解析。 |
| [third_party/profiles](../third_party/profiles) | External operator libraries selected for the wheel by CANN version and architecture. | 按 CANN 版本和目标架构配置随 wheel 打包的第三方算子库。 |
| [tests/python](../tests/python/README.md) | Tests through the public API, with shared accuracy checks and performance measurements. | 从公开接口运行测试，使用公共工具比较精度和测量性能。 |
| [docs/api](api) | Operator contracts by language and domain. Update both language pages and their indexes when changing a public API. | 按语言和功能组织接口契约。公开接口变更时同步更新中英文详情和索引。 |

For a concrete example, follow `apply_token_bitmask` from its [public API](../python/sgl_kernel_npu/sgl_kernel_npu/operators/sampler/apply_token_bitmask.py) to the [independent PyTorch implementation](../python/sgl_kernel_npu/sgl_kernel_npu/implementation/torch_native/sampler/apply_token_bitmask.py) or the [native Torch adapter](../csrc/sampler/apply_token_bitmask/torch_adapter.cpp). Its [accuracy test](../tests/python/operators/sampler/test_apply_token_bitmask.py) calls the public API with both implementations.

以 `apply_token_bitmask` 为例，同一个公开接口可选择仓内的原生算子和独立 PyTorch 实现。上面链接的测试通过公开接口分别运行两个实现，再比较结果。

## Component guides · 组件文档

- [Main Python package / 主包源码](../python/sgl_kernel_npu/README.md)
- [Logging module / 日志模块](logging.md)
- [DeepEP](../python/deep_ep/README.md) · [中文](../python/deep_ep/README.md#中文) · [HCCS benchmarks / 性能数据](../python/deep_ep/README.md#deepep-ascend-performance)
- [Torch Memory Saver](../contrib/torch_memory_saver/README.md)
- [Migrated attentions APIs](build.md#migrated-attentions-operators) · [attentions 算子迁移与旧插件](build_zh.md#从-attentions-插件迁移)

## Update documentation · 更新文档

From the repository root, install pre-commit in your Python environment and enable the Git hook once per clone. Before opening a pull request, run the last command to check all tracked files, just as the [Lint workflow](../.github/workflows/lint.yml) does.

在仓库根目录执行以下命令。前两条用于首次配置开发环境，安装 pre-commit 并为当前仓库启用 Git 提交钩子。提 PR 前运行最后一条，对所有已跟踪文件执行与 CI 相同的 pre-commit 检查。

```bash
python3 -m pip install pre-commit
pre-commit install
pre-commit run --all-files --show-diff-on-failure
```

If a hook edits files, review the diff. Fix any remaining issues and rerun the last command until all checks pass.

如果检查自动修改了文件，请先查看差异，修复剩余问题，再运行最后一条命令，直到检查全部通过。
