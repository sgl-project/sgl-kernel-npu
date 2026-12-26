"""Build one DeepGEMM extension and ship its JIT headers with the wheel."""

import os
from pathlib import Path

import torch_npu
from setuptools import find_packages, setup
from setuptools.command.build_py import build_py
from torch.utils.cpp_extension import BuildExtension, CppExtension

kernel = Path("../../csrc/deep_gemm/arch35").resolve()
cann = Path(os.environ["ASCEND_HOME_PATH"])
torch_npu_dir = Path(torch_npu.__file__).resolve().parent
includes = [
    cann / "include",
    torch_npu_dir / "include",
    torch_npu_dir / "include/third_party/acl/inc",
    kernel / "include",
    Path(os.environ["DEEP_JIT_ROOT"]) / "include",
]
libraries = ["ascendcl", "torch_npu", "dl"]

# Each family can land independently. Tag the wheel and isolate build outputs
# so switching branches cannot mix headers or Python modules across builds.
families = []
if (kernel / "apis/mega_moe.hpp").exists():
    families.append("ep8")
    libraries.extend(["hccl_fwk", "hccl", "hcomm"])
if (kernel / "apis/ops.hpp").exists():
    families.append("ops")
    includes.append(Path(os.environ["MAGIC_ENUM_ROOT"]) / "include")
variant = ".".join(families)


class BuildPy(build_py):
    """DeepJIT compiles device code from the installed wheel on first use."""

    def run(self):
        super().run()
        self.copy_tree(
            str(kernel / "include"), str(Path(self.build_lib) / "deep_gemm/include")
        )


setup(
    name="sgl-deepgemm-ascend",
    version=f"0.1.6+sgl.{variant}",
    packages=find_packages(include=["deep_gemm", "deep_gemm.*"]),
    license_files=["LICENSE"],
    options={"build": {"build_base": f"build/{variant}"}},
    ext_modules=[
        CppExtension(
            "deep_gemm._C",
            sources=[str(kernel / "python_api.cpp")],
            define_macros=[(f"DG_BUILD_{name.upper()}", "1") for name in families],
            include_dirs=[str(path) for path in includes],
            library_dirs=[str(cann / "lib64"), str(torch_npu_dir / "lib")],
            libraries=libraries,
            extra_compile_args=[
                "-std=c++20",
                "-O3",
                "-g1",
                "-Wno-psabi",
                "-fvisibility=hidden",
            ],
            extra_link_args=["-Wl,-Bsymbolic-functions"],
        )
    ],
    cmdclass={"build_ext": BuildExtension, "build_py": BuildPy},
    python_requires=">=3.10",
    zip_safe=False,
)
