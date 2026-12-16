"""CPU-only tests for the header-only logging module (csrc/utils/sgl_log.h).

Compiles the standalone C++ test harness in tests/csrc/sgl_log/test_sgl_log.cpp
and runs it. No Torch or NPU is required.
"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
LOG_HEADER_DIR = ROOT / "csrc" / "utils"
LOG_TEST_SOURCE = ROOT / "tests" / "csrc" / "sgl_log" / "test_sgl_log.cpp"
LOG_DISABLED_SOURCE = ROOT / "tests" / "csrc" / "sgl_log" / "test_sgl_log_disabled.cpp"


def _cxx_compiler():
    if os.name != "posix":
        return None
    for name in ("clang++", "g++", "c++"):
        path = shutil.which(name)
        if path:
            return path
    return None


@pytest.mark.skipif(_cxx_compiler() is None, reason="no C++17 compiler available")
def test_sgl_log_unit(tmp_path):
    compiler = _cxx_compiler()
    binary = tmp_path / "test_sgl_log"
    build = subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-pthread",
            "-O2",
            "-Wall",
            "-Wextra",
            "-I",
            str(LOG_HEADER_DIR),
            str(LOG_TEST_SOURCE),
            "-o",
            str(binary),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert build.returncode == 0, build.stdout + build.stderr

    result = subprocess.run(
        [str(binary), str(tmp_path / "scratch")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "test_sgl_log OK" in result.stdout


@pytest.mark.skipif(_cxx_compiler() is None, reason="no C++17 compiler available")
def test_sgl_log_disabled_macro(tmp_path):
    """SGL_LOG_DISABLE must compile all SGL_LOG_* statements out completely."""
    compiler = _cxx_compiler()
    binary = tmp_path / "test_sgl_log_disabled"
    build = subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-DSGL_LOG_DISABLE",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            str(LOG_HEADER_DIR),
            str(LOG_DISABLED_SOURCE),
            "-o",
            str(binary),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert build.returncode == 0, build.stdout + build.stderr
    result = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr


def test_python_runtime_level_api(tmp_path, monkeypatch):
    """The installed wheel exposes runtime level control to Python."""
    pytest.importorskip("torch")
    pytest.importorskip("torch_npu")
    sgl_kernel_npu = pytest.importorskip("sgl_kernel_npu")
    if not hasattr(sgl_kernel_npu, "set_log_level"):
        pytest.skip("installed sgl_kernel_npu wheel predates the logging API")

    old_level = sgl_kernel_npu.get_log_level()
    try:
        sgl_kernel_npu.set_log_level("DEBUG")
        assert sgl_kernel_npu.get_log_level() == "DEBUG"
        sgl_kernel_npu.set_log_level(2)
        assert sgl_kernel_npu.get_log_level() == "INFO"
        with pytest.raises(ValueError):
            sgl_kernel_npu.set_log_level("not-a-level")
        with pytest.raises(ValueError):
            sgl_kernel_npu.set_log_level(9)
        with pytest.raises(ValueError):
            sgl_kernel_npu.set_log_level(-1)
        with pytest.raises(TypeError):
            sgl_kernel_npu.set_log_level(True)
        with pytest.raises(TypeError):
            sgl_kernel_npu.set_log_level(None)

        monkeypatch.setenv("SGL_KERNEL_NPU_LOG_LEVEL", "ERROR")
        sgl_kernel_npu.reload_log_env()
        assert sgl_kernel_npu.get_log_level() == "ERROR"
        sgl_kernel_npu.flush_logs()

        # Runtime level is visible to C++ operators as well.
        log_file = tmp_path / "py_api.log"
        monkeypatch.setenv("SGL_KERNEL_NPU_LOG_FILE", str(log_file))
        monkeypatch.setenv("SGL_KERNEL_NPU_LOG_TO_CONSOLE", "0")
        sgl_kernel_npu.reload_log_env()
        sgl_kernel_npu.set_log_level("INFO")
        assert sgl_kernel_npu.get_log_level() == "INFO"
    finally:
        sgl_kernel_npu.set_log_level(old_level)
        monkeypatch.delenv("SGL_KERNEL_NPU_LOG_LEVEL", raising=False)
        monkeypatch.delenv("SGL_KERNEL_NPU_LOG_FILE", raising=False)
        monkeypatch.delenv("SGL_KERNEL_NPU_LOG_TO_CONSOLE", raising=False)
        sgl_kernel_npu.reload_log_env()
