"""Exercise the root setup.py and inspect real wheels without an Ascend SDK."""

import importlib.util
import json
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("arch", "compute_units"),
    [("2201", ["ascend910b", "ascend910_93"]), ("3510", ["ascend950"])],
)
def test_operator_wheel(tmp_path, monkeypatch, arch, compute_units):
    monkeypatch.syspath_prepend(str(PROJECT_ROOT / "python/sgl_kernel_npu"))
    from build_tools import cann, torch_wheel

    spec = importlib.util.spec_from_file_location(
        "build_setup", PROJECT_ROOT / "setup.py"
    )
    setup = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(setup)
    # Keep setup.py's output cleanup away from the developer's wheels.
    setup.PROJECT_ROOT = tmp_path

    # Stand in for native compilation and the version imports in bdist_wheel.
    vendor = tmp_path / "vendor"
    vendor.mkdir()
    (vendor / "version.info").write_text(arch)
    native = cann.CannBuild(
        directory=tmp_path / "cann",
        cann_operators=("apply_token_bitmask",),
        vendor=vendor,
        arch_version=arch,
        selection_kind="custom",
    )
    lib = tmp_path / "torch/lib/libsgl_kernel_npu.so"
    lib.parent.mkdir(parents=True)
    lib.write_bytes(b"stub")
    for module in ("torch", "torch_npu"):
        (tmp_path / f"{module}.py").write_text('__version__ = "2.13.0"\n')
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))

    def skip_cmake(command, *args, **kwargs):
        if command[0] != "cmake":
            return cann.run(command, *args, **kwargs)

    monkeypatch.setattr(torch_wheel, "run", skip_cmake)
    with patch.object(setup, "build_cann", return_value=native) as build_cann:
        setup.main(
            [
                "--arch-version",
                arch,
                "--ops",
                "apply_token_bitmask",
                "--without-third-party",
            ]
        )
    assert build_cann.call_args.args == (arch, native.cann_operators)

    (wheel,) = (tmp_path / "output").glob("*.whl")
    assert f"-1_refactor_{arch}_custom_" in wheel.name
    with ZipFile(wheel) as archive:
        names = archive.namelist()
        assert "sgl_kernel_npu/operators/norm/gemma_rmsnorm.py" in names
        assert (
            "sgl_kernel_npu/implementation/torch_native/norm/gemma_rmsnorm.py" in names
        )
        assert "sgl_kernel_npu/lib/libsgl_kernel_npu.so" in names
        assert "sgl_kernel_npu/norm/gemma_rmsnorm.py" not in names
        assert not any("target_providers/" in name for name in names)
        assert (
            archive.read(
                "sgl_kernel_npu/_cann/vendors/sgl_kernel_npu/version.info"
            ).decode()
            == arch
        )
        manifest = json.loads(archive.read("sgl_kernel_npu/_build_manifest.json"))
        assert manifest["arch_version"] == arch
        assert manifest["compute_units"] == compute_units
        assert manifest["operators"] == ["apply_token_bitmask"]
