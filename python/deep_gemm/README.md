# DeepGEMM-Ascend on arch35

[中文](#中文)

`bash build.sh -a deepgemm` builds one optional `sgl-deepgemm-ascend` wheel
from the [native sources](../../csrc/deep_gemm/arch35) in this checkout.
The wheel contains the `deep_gemm` Python module, one C++ extension and the
headers DeepJIT uses to compile device kernels on first use. The default
`sgl_kernel_npu` build stays independent.

## Build

Use Linux AArch64, Python 3.10+, matching PyTorch and torch_npu packages,
CANN, Git, setuptools, wheel, ninja and the elfutils development headers
(`libdw-dev` on Ubuntu). The build uses CANN's HCC compiler unless you
set `CXX` to a C++20 compiler with `<format>` support.

From a clean checkout, run the following commands at the repository root.

```bash
source /usr/local/Ascend/cann/set_env.sh
bash build.sh -a deepgemm
python3 -m pip install --no-deps --force-reinstall output/sgl_deepgemm_ascend-*.whl
python3 -c 'import deep_gemm; print(deep_gemm.__version__, deep_gemm.__file__)'
```

The version identifies the compiled kernels. `ep8` includes MegaMoE,
`ops` includes routing, matmul and MQA, and `ep8.ops` includes both.
When switching branches, install only the wheel from the current build.
The full DeepSeek distribution also installs `deep_gemm`. Use a separate
environment for that distribution to avoid overwriting files.

For offline builds, set `DEEP_JIT_ROOT` and, for `ops`, `MAGIC_ENUM_ROOT` to
source trees at the revisions pinned in [build.sh](build.sh). No checkout
of DeepGEMM-Ascend is needed.

## Source layout

- [apis](../../csrc/deep_gemm/arch35/apis) contains host entry points.
  [python_api.cpp](../../csrc/deep_gemm/arch35/python_api.cpp) binds them to one runtime.
- [jit_kernels](../../csrc/deep_gemm/arch35/jit_kernels) selects and launches kernels.
  [include/deep_gemm](../../csrc/deep_gemm/arch35/include/deep_gemm) contains device code.
- See the [API index](../../docs/api/en/API_list.md) for the operators in this checkout.
  Each API links to its build and validation instructions.

Track [DeepSeek's official main](https://github.com/deepseek-ai/DeepGEMM-Ascend)
for updates. Keep shared JIT code and device headers in one place. Validate all
enabled operator families after changing either.

## 中文

从仓库根目录执行[构建命令](#build)。当前源码中的算子共用一个 wheel、一个 C++ 扩展
和一套 JIT 头文件。版本尾缀 `ep8` 对应 MegaMoE，`ops` 对应路由、
矩阵乘和 MQA，`ep8.ops` 包含两组算子。只安装本次生成的 wheel。DeepSeek 官方完整
发行包也使用 `deep_gemm` 模块名，请分开环境安装。

离线构建时，将 `DEEP_JIT_ROOT` 指向指定版本的源码，包含 `ops` 时还要配置
`MAGIC_ENUM_ROOT`。版本见[构建脚本](build.sh)。各算子的调用与测试方法见
[API 索引](../../docs/api/zh/API_list.md)。升级以 DeepSeek 官方 main 为准，
修改公共头文件和 JIT 后要验证当前源码包含的所有算子。
