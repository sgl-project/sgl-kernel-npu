"""Exercise both CMake probes without installing Torch or the Ascend toolkit."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def configure(tmp_path, version, npu_init):
    packages = tmp_path / "stub packages"
    for name in ("torch", "torch_npu", "pybind11"):
        (packages / name).mkdir(parents=True)
        (packages / name / "__init__.py").touch()
    (packages / "torch" / "TorchConfig.cmake").touch()
    (packages / "torch" / "__init__.py").write_text(
        f"""from pathlib import Path
from types import SimpleNamespace
utils = SimpleNamespace(cmake_prefix_path=Path(__file__).parent)
__version__ = {version!r}
def compiled_with_cxx11_abi():
    return False
"""
    )
    (packages / "torch_npu" / "__init__.py").write_text(npu_init)
    (tmp_path / "CMakeLists.txt").write_text(
        """cmake_minimum_required(VERSION 3.20)
project(probe LANGUAGES CXX)
include("${ROOT}/csrc/cmake/torch.cmake")
include("${ROOT}/cmake/config_envs.cmake")
add_library(probe STATIC probe.cpp)
sgl_target_torch_standard(probe "${torch_version}")
get_target_property(features probe COMPILE_FEATURES)
file(WRITE "${CMAKE_BINARY_DIR}/fields.txt"
    "${torch_prefix}|${torch_npu_root}|${torch_version}|${features}|"
    "${TORCH_DIR}|${TORCH_NPU_DIR}|${PYBIND11_DIR}|${TORCH_API_ENABLED}|${TORCH_VERSION}")
"""
    )
    (tmp_path / "probe.cpp").touch()
    return subprocess.run(
        [
            "cmake",
            "-S",
            ".",
            "-B",
            "build",
            f"-DROOT={ROOT}",
            f"-DPython3_EXECUTABLE={sys.executable}",
            f"-DPYTHON_EXECUTABLE={sys.executable}",
        ],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(packages)},
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize(
    "version,standard", [("2.10.0", 17), ("2.13.0", 17), ("2.14.0+cpu", 20)]
)
def test_import_logs_do_not_shift_fields(tmp_path, version, standard):
    result = configure(
        tmp_path, version, "print('startup')\nprint('loading NPU', end='')"
    )
    assert result.returncode == 0, result.stdout + result.stderr
    packages = tmp_path / "stub packages"
    torch = str(packages / "torch")
    npu = str(packages / "torch_npu")
    assert (tmp_path / "build/fields.txt").read_text().split("|") == [
        torch,
        npu,
        version,
        f"cxx_std_{standard}",
        torch,
        npu,
        str(packages / "pybind11"),
        "False",
        version,
    ]


@pytest.mark.parametrize(
    "npu_init,expected",
    [
        ("raise RuntimeError('import failed')", "RuntimeError: import failed"),
        ("", "did not report torch_version"),
    ],
)
def test_probe_failure_preserves_diagnostics(tmp_path, npu_init, expected):
    result = configure(
        tmp_path,
        "",
        "import sys\nprint('startup')\nprint('diagnostic', file=sys.stderr)\n"
        + npu_init,
    )
    assert result.returncode != 0
    assert expected in result.stderr
    assert "startup" in result.stderr
    assert "diagnostic" in result.stderr
