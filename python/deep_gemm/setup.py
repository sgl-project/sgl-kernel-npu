"""Build the standalone Ascend extension and ship its JIT headers in the wheel."""

import os
from pathlib import Path

import torch_npu
from setuptools import setup
from setuptools.command.build_py import build_py
from torch.utils.cpp_extension import BuildExtension, CppExtension

kernel = Path("../../csrc/moe/mega_moe_arch35")
cann = Path(os.environ["ASCEND_HOME_PATH"])
torch_npu_dir = Path(torch_npu.__file__).resolve().parent
deep_jit = Path(os.environ["DEEP_JIT_ROOT"]).resolve()


class BuildPy(build_py):
    """DeepJIT compiles device code from the installed wheel on first use."""

    def run(self):
        super().run()
        self.copy_tree(
            str(kernel / "include"), str(Path(self.build_lib) / "deep_gemm/include")
        )


setup(
    name="sgl-deepgemm-ascend",
    version="0.1.6+sgl.ep8",
    packages=["deep_gemm", "deep_gemm.mega"],
    ext_modules=[
        CppExtension(
            "deep_gemm._C",
            sources=[str(kernel / "python_api.cpp")],
            include_dirs=[
                str(cann / "include"),
                str(torch_npu_dir / "include"),
                str(torch_npu_dir / "include/third_party/acl/inc"),
                str(kernel.resolve() / "include"),
                str(deep_jit / "include"),
            ],
            library_dirs=[str(cann / "lib64"), str(torch_npu_dir / "lib")],
            libraries=["ascendcl", "hccl_fwk", "hccl", "hcomm", "torch_npu", "dl"],
            extra_compile_args=["-std=c++20", "-O3", "-g1", "-Wno-psabi"],
            extra_link_args=["-Wl,-Bsymbolic-functions"],
        )
    ],
    cmdclass={"build_ext": BuildExtension, "build_py": BuildPy},
    python_requires=">=3.10",
    zip_safe=False,
)
