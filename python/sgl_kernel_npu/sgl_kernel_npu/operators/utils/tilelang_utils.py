"""Optional TileLang-Ascend runtime detection for arch35 auto-dispatch."""

from __future__ import annotations

import importlib.util
import os
import shutil
from functools import lru_cache
from pathlib import Path

_ASC_SIMD_RELPATHS = (
    Path("asc/include/c_api/asc_simd.h"),
    Path("x86_64-linux/asc/include/c_api/asc_simd.h"),
    Path("aarch64-linux/asc/include/c_api/asc_simd.h"),
)


def _find_bisheng() -> Path | None:
    """Locate bisheng following TileLang's BISHENG_HOME -> PATH search order."""
    bisheng_home = os.environ.get("BISHENG_HOME", "")
    if bisheng_home:
        candidate = Path(bisheng_home) / "bin" / "bisheng"
        if candidate.is_file():
            return candidate
    path = shutil.which("bisheng")
    return Path(path) if path is not None else None


def _has_ld_lld(bisheng_path: Path) -> bool:
    """Return True when CCE-capable ld.lld is discoverable by TileLang."""
    candidates: list[Path] = []
    for env_name in ("BISHENG_HOME", "ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME"):
        root = os.environ.get(env_name)
        if root:
            root_path = Path(root)
            candidates.extend((root_path / "bin" / "ld.lld", root_path / "ld.lld"))
    candidates.append(bisheng_path.with_name("ld.lld"))
    if any(candidate.is_file() for candidate in candidates):
        return True
    return shutil.which("ld.lld") is not None


def _has_asc_simd_header(bisheng_path: Path) -> bool:
    """Return True when CANN ships c_api/asc_simd.h required by TileLang SimdVF."""
    roots: list[Path] = []
    for env_name in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME"):
        root = os.environ.get(env_name)
        if root:
            roots.append(Path(root))
    roots.append(bisheng_path.parent.parent)
    for root in roots:
        for relpath in _ASC_SIMD_RELPATHS:
            if (root / relpath).is_file():
                return True
    return False


@lru_cache(maxsize=1)
def tilelang_available() -> bool:
    """Return True when TileLang-Ascend and its CANN 9.2+ toolchain are ready.

    Performs pure filesystem/spec checks without importing ``tilelang`` so
    operator discovery keeps zero import side effects.
    """
    if os.environ.get("SGL_NPU_DISABLE_TILELANG", "0") == "1":
        return False
    spec = importlib.util.find_spec("tilelang")
    if spec is None:
        return False
    search_locs = spec.submodule_search_locations or ()
    if not any(
        (Path(loc) / "ascend" / "language" / "simd.py").is_file() for loc in search_locs
    ):
        return False
    bisheng_path = _find_bisheng()
    if bisheng_path is None:
        return False
    if not _has_ld_lld(bisheng_path):
        return False
    return _has_asc_simd_header(bisheng_path)


@lru_cache(maxsize=1)
def tilelang_npuir_available() -> bool:
    """Return True when tilelang-mlir-ascend (target="npuir") is ready for arch22.

    Performs pure filesystem/spec checks without importing ``tilelang`` so
    operator discovery keeps zero import side effects.
    """
    if os.environ.get("SGL_NPU_DISABLE_TILELANG", "0") == "1":
        return False
    spec = importlib.util.find_spec("tilelang")
    if spec is None:
        return False
    search_locs = spec.submodule_search_locations or ()
    if not any(
        (Path(loc) / "language" / "customize_npuir.py").is_file() for loc in search_locs
    ):
        return False
    return shutil.which("bishengir-compile") is not None
