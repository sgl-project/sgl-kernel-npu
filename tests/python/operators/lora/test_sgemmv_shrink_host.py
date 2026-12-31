# SPDX-License-Identifier: Apache-2.0
"""Host-side C++17 tests for sgemmv_shrink 64-bit offsets and launch bounds."""

import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def configure_public_interface_test():
    """Override the NPU-requiring operators fixture; this test runs on host CPU."""
    yield


def test_sgemmv_shrink_64bit_weight_offset_host(tmp_path):
    """Verify 64-bit LoRA weight offsets (>UINT32_MAX) and launch bounds on host."""
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("C++ compiler not installed")

    repo_root = Path(__file__).resolve().parents[4]
    kernel_dir = repo_root / "csrc" / "lora" / "sgemmv_shrink" / "op_kernel"
    test_src = repo_root / "tests" / "csrc" / "lora" / "test_sgemmv_shrink_offset.cpp"
    binary = tmp_path / "test_sgemmv_shrink_offset"

    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            str(kernel_dir),
            str(test_src),
            "-o",
            str(binary),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    result = subprocess.run([str(binary)], check=True, capture_output=True, text=True)
    assert "test_sgemmv_shrink_offset OK" in result.stdout
