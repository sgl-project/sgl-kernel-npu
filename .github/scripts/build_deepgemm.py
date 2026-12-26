"""Build the pinned DeepGEMM-Ascend wheel without invoking either setup.py."""

import ast
import os
import shutil
import subprocess
import sys
from contextlib import chdir
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from setuptools import Distribution, Extension, find_packages
from torch.utils.cpp_extension import include_paths


def omit_syrk(csrc, package):
    # CANN 9.2 has neither the SYRK header nor the runtime symbols. Work on
    # staged files so the stub generator and compiler see the same bindings.
    header = csrc / "apis/aclnn.hpp"
    code = header.read_text()
    start = code.index("static void batched_syrk(")
    end = code.index("\n}\n", start) + len("\n}\n")
    header.write_text(
        "".join(
            line
            for line in (code[:start] + code[end:]).splitlines(keepends=True)
            if "aclnn_gemm_syrk.h" not in line and 'm.def("batched_syrk"' not in line
        )
    )
    init = package / "__init__.py"
    init.write_text(init.read_text().replace("batched_syrk, ", ""))


def stage_package(source, revision):
    sys.path.insert(0, str(source))
    from scripts.generate_pyi import generate_pyi_file

    package = Path("deep_gemm")
    shutil.copytree(
        source / package, package, ignore=shutil.ignore_patterns("__pycache__")
    )
    csrc = source / "csrc"
    variant = "full"
    cann = Path(os.environ["ASCEND_HOME_PATH"])
    if not (cann / "include/aclnnop/aclnn_gemm_syrk.h").is_file():
        csrc = shutil.copytree(csrc, Path.cwd() / "csrc")
        omit_syrk(csrc, package)
        variant = "cann92.nosyrk"
    generate_pyi_file("_C", csrc / "apis", package)
    init = (package / "__init__.py").read_text()
    # Separate wheels and DeepJIT caches built against different PyTorch releases.
    upstream_version = next(
        line for line in init.splitlines() if line.startswith("__version__ =")
    )
    version = ast.literal_eval(upstream_version.split("=", 1)[1].strip())
    torch_version = torch.__version__.split("+", 1)[0]
    version = f"{version}+sgl.{revision[:12]}.torch{torch_version}.{variant}"
    (package / "__init__.py").write_text(
        init.replace(upstream_version, f'__version__ = "{version}"', 1)
    )
    for name, repo in {
        "DeepGEMM": source,
        "DeepJIT": source / "third-party/deep-jit",
        "magic_enum": source / "third-party/magic_enum",
    }.items():
        shutil.copy2(repo / "LICENSE", package / f"LICENSE-{name}")
    return version, csrc


def stage_deep_jit(source):
    # DeepJIT 18fe520 hardcodes aarch64-linux. CANN's asc symlink selects the
    # host architecture. Override just this header in the temporary build tree.
    include = source / "third-party/deep-jit/include"
    backend = Path("deep_jit/backend/ascend/backend.hpp")
    overlay = Path.cwd() / "include"
    staged = overlay / backend
    staged.parent.mkdir(parents=True, exist_ok=True)
    header = (include / backend).read_text()
    staged.write_text(
        header.replace('"aarch64-linux/asc/include/adv_api"', '"asc/include/adv_api"')
    )
    return [str(overlay), str(include)]


def extension(source, csrc):
    cann = Path(os.environ["ASCEND_HOME_PATH"])
    npu = Path(find_spec("torch_npu").origin).parent
    torch_lib = Path(torch.__file__).parent / "lib"
    return Extension(
        "deep_gemm._C",
        sources=[str(csrc / "python_api.cpp")],
        include_dirs=[
            str(cann / "include"),
            str(npu / "include"),
            str(npu / "include/third_party/acl/inc"),
            str(source / "deep_gemm/include"),
            *stage_deep_jit(source),
            str(source / "third-party/magic_enum/include"),
            *include_paths(),
        ],
        library_dirs=[str(cann / "lib64"), str(npu / "lib"), str(torch_lib)],
        libraries=[
            "c10",
            "torch",
            "torch_cpu",
            "torch_python",
            "ascendcl",
            "hccl_fwk",
            "hccl",
            "hcomm",
            "torch_npu",
            "opapi",
            "dl",
        ],
        define_macros=[
            ("_GLIBCXX_USE_CXX11_ABI", str(int(torch.compiled_with_cxx11_abi()))),
            ("deep_gemm", "sgl_deep_gemm_host"),
        ],
        extra_compile_args=[
            # CANN HCC uses a sysroot without libdw-dev. Keep its headers first.
            "-idirafter",
            "/usr/include",
            "-std=c++20",
            "-O3",
            "-g0",
            "-fvisibility=hidden",
            "-fno-gnu-unique",
        ],
        extra_link_args=["-Wl,-Bsymbolic"],
    )


def build(source, output):
    revision = subprocess.check_output(
        ["git", "-C", source, "rev-parse", "HEAD"], text=True
    ).strip()
    print(f"Building DeepGEMM-Ascend at {revision}", flush=True)
    version, csrc = stage_package(source, revision)
    dist = Distribution(
        {
            "script_name": __file__,
            "name": "sgl-deepgemm-ascend",
            "version": version,
            "packages": find_packages(include=["deep_gemm", "deep_gemm.*"]),
            "install_requires": ["tilelang"],
            "package_data": {"deep_gemm": ["_C.pyi", "LICENSE-*", "include/**/*"]},
            "ext_modules": [extension(source, csrc)],
        }
    )
    dist.get_command_obj("bdist_wheel").dist_dir = str(output)
    dist.run_command("bdist_wheel")


if __name__ == "__main__":
    source, output = (Path(arg).resolve() for arg in sys.argv[1:])
    with TemporaryDirectory() as work, chdir(work):
        build(source, output)
