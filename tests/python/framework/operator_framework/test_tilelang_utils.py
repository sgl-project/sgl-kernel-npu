"""Unit tests for optional TileLang-Ascend runtime detection and hardware helpers."""

from __future__ import annotations

import importlib.machinery
import sys

import pytest


def _make_fake_tilelang_spec(root):
    spec = importlib.machinery.ModuleSpec("tilelang", loader=None, is_package=True)
    spec.submodule_search_locations = [str(root)]
    return spec


def test_tilelang_probes_never_import_tilelang(package_factory, monkeypatch):
    """Probing TileLang availability must not import tilelang into sys.modules."""
    had_tilelang = "tilelang" in sys.modules
    if not had_tilelang:
        monkeypatch.delenv("SGL_NPU_DISABLE_TILELANG", raising=False)
        tl_utils = package_factory().import_module("operators.utils.tilelang_utils")
        tl_utils.clear_tilelang_availability_cache()
        tl_utils.tilelang_available()
        tl_utils.tilelang_npuir_available()
        assert "tilelang" not in sys.modules


def test_arch35_probe_checks_all_prerequisites(package_factory, monkeypatch, tmp_path):
    """arch35 probe requires simd.py, bisheng, ld.lld, and c_api/asc_simd.h."""
    pkg = package_factory()
    tl_utils = pkg.import_module("operators.utils.tilelang_utils")
    tl_utils.clear_tilelang_availability_cache()

    pkg_dir = tmp_path / "tilelang"
    simd_py = pkg_dir / "ascend" / "language" / "simd.py"
    simd_py.parent.mkdir(parents=True)
    simd_py.write_text("# stub\n")

    cann_root = tmp_path / "cann"
    bisheng = cann_root / "bin" / "bisheng"
    ld_lld = cann_root / "bin" / "ld.lld"
    asc_simd_h = cann_root / "asc" / "include" / "c_api" / "asc_simd.h"
    bisheng.parent.mkdir(parents=True)
    asc_simd_h.parent.mkdir(parents=True)
    bisheng.write_text("")
    ld_lld.write_text("")
    asc_simd_h.write_text("")

    monkeypatch.delenv("SGL_NPU_DISABLE_TILELANG", raising=False)
    monkeypatch.setenv("BISHENG_HOME", str(cann_root))
    monkeypatch.setenv("ASCEND_HOME_PATH", str(cann_root))
    monkeypatch.delenv("ASCEND_TOOLKIT_HOME", raising=False)
    monkeypatch.setattr(
        tl_utils.importlib.util,
        "find_spec",
        lambda name: _make_fake_tilelang_spec(pkg_dir) if name == "tilelang" else None,
    )
    monkeypatch.setattr(tl_utils.shutil, "which", lambda _cmd: None)

    assert tl_utils.tilelang_available() is True
    assert (
        tl_utils.tilelang_available_for_generation(pkg.generation.Generation.ARCH35)
        is True
    )

    # Kill-switch takes effect dynamically even with a warm probe cache
    monkeypatch.setenv("SGL_NPU_DISABLE_TILELANG", "1")
    assert tl_utils.tilelang_available() is False
    assert (
        tl_utils.tilelang_available_for_generation(pkg.generation.Generation.ARCH35)
        is False
    )
    monkeypatch.delenv("SGL_NPU_DISABLE_TILELANG", raising=False)

    # Removing asc_simd.h (e.g. CANN 9.1) disables arch35 TileLang cleanly
    asc_simd_h.unlink()
    tl_utils.clear_tilelang_availability_cache()
    assert tl_utils.tilelang_available() is False


def test_arch22_npuir_probe_checks_all_prerequisites(
    package_factory, monkeypatch, tmp_path
):
    """arch22 NPUIR probe requires customize_npuir.py and bishengir-compile."""
    pkg = package_factory()
    tl_utils = pkg.import_module("operators.utils.tilelang_utils")
    tl_utils.clear_tilelang_availability_cache()

    pkg_dir = tmp_path / "tilelang_npuir"
    npuir_py = pkg_dir / "language" / "customize_npuir.py"
    npuir_py.parent.mkdir(parents=True)
    npuir_py.write_text("# stub\n")

    monkeypatch.delenv("SGL_NPU_DISABLE_TILELANG", raising=False)
    monkeypatch.setattr(
        tl_utils.importlib.util,
        "find_spec",
        lambda name: _make_fake_tilelang_spec(pkg_dir) if name == "tilelang" else None,
    )
    monkeypatch.setattr(
        tl_utils.shutil,
        "which",
        lambda cmd: (
            "/usr/bin/bishengir-compile" if cmd == "bishengir-compile" else None
        ),
    )

    assert tl_utils.tilelang_npuir_available() is True
    assert (
        tl_utils.tilelang_available_for_generation(pkg.generation.Generation.ARCH22)
        is True
    )

    # Kill-switch disables NPUIR dynamically
    monkeypatch.setenv("SGL_NPU_DISABLE_TILELANG", "1")
    assert tl_utils.tilelang_npuir_available() is False
    assert (
        tl_utils.tilelang_available_for_generation(pkg.generation.Generation.ARCH22)
        is False
    )
    monkeypatch.delenv("SGL_NPU_DISABLE_TILELANG", raising=False)

    # Missing bishengir-compile disables NPUIR cleanly
    monkeypatch.setattr(tl_utils.shutil, "which", lambda _cmd: None)
    tl_utils.clear_tilelang_availability_cache()
    assert tl_utils.tilelang_npuir_available() is False


def test_device_utils_core_counts_and_helpers(
    npu_runtime, package_factory, monkeypatch
):
    """Shared implementation device utils match NPU properties and raise on failure."""
    import torch_npu

    pkg = package_factory()
    dev_utils = pkg.import_module("implementation.utils.device_utils")
    dev_utils.clear_npu_core_counts_cache()

    current_dev = torch_npu.npu.current_device()
    props = torch_npu.npu.get_device_properties(current_dev)
    assert dev_utils.get_npu_core_counts(current_dev) == (
        props.cube_core_num,
        props.vector_core_num,
    )
    assert dev_utils.get_npu_core_counts() == (
        props.cube_core_num,
        props.vector_core_num,
    )

    t = npu_runtime.torch.empty(1, device="npu")
    assert dev_utils.device_index_of(t) == current_dev
    assert isinstance(dev_utils.is_arch35(), bool)
    assert dev_utils.is_arch35() is (
        pkg.generation.get_hardware().generation is pkg.generation.Generation.ARCH35
    )

    # Verify pyACL fallback returns exact hardware core counts when torch_npu query fails
    monkeypatch.setattr(
        dev_utils.torch.npu,
        "get_device_properties",
        lambda _idx: (_ for _ in ()).throw(RuntimeError("mock")),
    )
    dev_utils.clear_npu_core_counts_cache()
    assert dev_utils.get_npu_core_counts(current_dev) == (
        props.cube_core_num,
        props.vector_core_num,
    )

    # Raising RuntimeError when both torch.npu and acl fail avoids silent mis-tiling
    monkeypatch.setitem(sys.modules, "acl", None)
    dev_utils.clear_npu_core_counts_cache()
    with pytest.raises(RuntimeError, match="Failed to detect NPU AIC/AIV core counts"):
        dev_utils.get_npu_core_counts(0)
