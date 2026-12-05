from pathlib import Path
from runpy import run_path

import pytest

SOURCE = (
    Path(__file__).resolve().parents[3]
    / "python/sgl_kernel_npu/sgl_kernel_npu/operators/utils/cann.py"
)


@pytest.fixture
def detect_cann_version(monkeypatch, tmp_path):
    monkeypatch.setenv("ASCEND_HOME_PATH", str(tmp_path))
    return run_path(str(SOURCE))["detect_cann_version"]


@pytest.mark.parametrize(
    ("value", "release"),
    [
        ("9.1.0", "9.1.0"),
        ("9.2.0", "9.2.0"),
        ("9.3.0", "9.3.0"),
        ("9.3.0-beta.1", "9.3.0"),
        ("9.3.0-rc1", "9.3.0"),
        ("9.3.0.alpha001", "9.3.0"),
    ],
)
def test_detect_sdk_release(detect_cann_version, tmp_path, value, release):
    (tmp_path / "version.cfg").write_text(f"Version = {value}\n")
    assert detect_cann_version() == release


@pytest.mark.parametrize("value", ["latest", "v9.3.0", "9.3", "9.3.0.1", "9.3.0-"])
def test_unparseable_sdk_release(detect_cann_version, tmp_path, value):
    (tmp_path / "version.cfg").write_text(f"Version={value}\n")
    with pytest.raises(RuntimeError, match="Cannot read an exact CANN release"):
        detect_cann_version()


def test_sdk_release_falls_back_to_compiler_metadata(detect_cann_version, tmp_path):
    (tmp_path / "version.cfg").write_text("Version=unknown\n")
    compiler = tmp_path / "compiler"
    compiler.mkdir()
    (compiler / "version.info").write_text("version_dir=9.3.0-beta.1\n")
    assert detect_cann_version() == "9.3.0"


def test_missing_sdk_version_files(detect_cann_version):
    with pytest.raises(RuntimeError, match="Cannot read an exact CANN release"):
        detect_cann_version()


def test_unconfigured_sdk(detect_cann_version, monkeypatch):
    monkeypatch.delenv("ASCEND_HOME_PATH")
    with pytest.raises(RuntimeError, match="ASCEND_HOME_PATH is missing"):
        detect_cann_version()
