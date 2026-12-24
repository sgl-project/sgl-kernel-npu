"""Build the pinned DeepGEMM POD sources for SGLang without either setup.py."""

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
from setuptools import Distribution, Extension
from torch.utils.cpp_extension import include_paths


def stage_package(source, revision):
    # Reuse the provider's operator selection, API bindings and JIT header closure.
    sys.path.insert(0, str(source))
    from scripts.generate_pyi import generate_pyi_file
    from scripts.pod_package import (
        API_HEADERS,
        kernel_headers,
        package_initializer,
        stage_native_sources,
    )

    package = Path("deep_gemm")
    native = stage_native_sources(source, Path.cwd(), package.name)
    api = Path("apis")
    api.mkdir()
    for name in API_HEADERS:
        shutil.copy2(native / "apis" / name, api)
    generate_pyi_file("_C", api, package)
    stubs = ast.parse((package / "_C.pyi").read_text())
    bindings = {node.name for node in stubs.body if isinstance(node, ast.FunctionDef)}

    upstream = source / "deep_gemm"
    init = package_initializer((upstream / "__init__.py").read_text(), bindings)
    # Separate wheels and DeepJIT caches built against different PyTorch releases.
    upstream_version = next(
        line for line in init.splitlines() if line.startswith("__version__ =")
    )
    version = ast.literal_eval(upstream_version.split("=", 1)[1].strip())
    torch_version = torch.__version__.split("+", 1)[0]
    version = f"{version}+sgl.{revision[:12]}.torch{torch_version}"
    (package / "__init__.py").write_text(
        init.replace(upstream_version, f'__version__ = "{version}"', 1)
    )
    shutil.copytree(
        upstream / "mega",
        package / "mega",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    headers = []
    for name in kernel_headers(upstream / "include"):
        path = Path("include") / name
        (package / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(upstream / path, package / path)
        headers.append(path.as_posix())
    for name, repo in {
        "DeepGEMM": source,
        "DeepJIT": source / "third-party/deep-jit",
        "magic_enum": source / "third-party/magic_enum",
    }.items():
        shutil.copy2(repo / "LICENSE", package / f"LICENSE-{name}")
    return native / "python_api.cpp", version, headers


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


def extension(source, entry):
    cann = Path(os.environ["ASCEND_HOME_PATH"])
    npu = Path(find_spec("torch_npu").origin).parent
    torch_lib = Path(torch.__file__).parent / "lib"
    return Extension(
        "deep_gemm._C",
        sources=[str(entry)],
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
    entry, version, headers = stage_package(source, revision)
    dist = Distribution(
        {
            "script_name": __file__,
            "name": "sgl-deepgemm-ascend",
            "version": version,
            "packages": ["deep_gemm", "deep_gemm.mega"],
            "package_data": {"deep_gemm": ["_C.pyi", "LICENSE-*", *headers]},
            "ext_modules": [extension(source, entry)],
        }
    )
    dist.get_command_obj("bdist_wheel").dist_dir = str(output)
    dist.run_command("bdist_wheel")


if __name__ == "__main__":
    source, output = (Path(arg).resolve() for arg in sys.argv[1:])
    with TemporaryDirectory() as work, chdir(work):
        build(source, output)
