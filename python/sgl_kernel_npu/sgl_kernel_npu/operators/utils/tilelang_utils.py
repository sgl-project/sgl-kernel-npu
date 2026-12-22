"""Optional TileLang-Ascend runtime detection for arch35 and arch22 auto-dispatch.

Supports both Ascend TileLang ecosystems as optional runtime-JIT backends with
zero import-time side effects:

- **Ascend 950 (``arch35`` / ``dav-3510``)**: ``tile-ai/tilelang-ascend``
  (``SimdVF`` / ``MixedKernel``, requires ``tilelang/ascend/language/simd.py``,
  ``bisheng``, ``ld.lld``, and CANN 9.2+ ``c_api/asc_simd.h``).
- **Ascend 910B / A2 / A3 (``arch22`` / ``dav-c220``)**:
  ``tile-ai/tilelang-mlir-ascend`` (``target="npuir"``, requires
  ``tilelang/language/customize_npuir.py`` and ``bishengir-compile``).

Set ``SGL_NPU_DISABLE_TILELANG=1`` to disable TileLang ``impl="auto"`` dispatch
at runtime (explicit ``impl="tilelang"`` still runs).
"""

from __future__ import annotations

import importlib.util
import inspect
import os
import shutil
from functools import lru_cache
from pathlib import Path

from .generation import Generation, get_hardware

_ASC_SIMD_RELPATHS = (
    Path("asc/include/c_api/asc_simd.h"),
    Path("x86_64-linux/asc/include/c_api/asc_simd.h"),
    Path("aarch64-linux/asc/include/c_api/asc_simd.h"),
)


def _tilelang_disabled_by_env() -> bool:
    return os.environ.get("SGL_NPU_DISABLE_TILELANG", "0") == "1"


def _is_executable_file(path: Path) -> bool:
    return path.is_file() and os.access(path, os.X_OK)


def _find_bisheng() -> Path | None:
    """Locate bisheng following TileLang's BISHENG_HOME -> PATH search order."""
    bisheng_home = os.environ.get("BISHENG_HOME", "")
    if bisheng_home:
        candidate = Path(bisheng_home) / "bin" / "bisheng"
        if _is_executable_file(candidate):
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
    if any(_is_executable_file(candidate) for candidate in candidates):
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
def _tilelang_arch35_toolchain_ready() -> bool:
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
def _tilelang_npuir_toolchain_ready() -> bool:
    spec = importlib.util.find_spec("tilelang")
    if spec is None:
        return False
    search_locs = spec.submodule_search_locations or ()
    if not any(
        (Path(loc) / "language" / "customize_npuir.py").is_file() for loc in search_locs
    ):
        return False
    return shutil.which("bishengir-compile") is not None


@lru_cache(maxsize=1)
def _tilelang_arch35_api_ready() -> bool:
    """Verify the installed TileLang-Ascend exports the arch35 kernel APIs."""
    try:
        import tilelang.ascend.language as T
        from tilelang.ascend.language import simd as S
    except Exception:
        return False
    required = ("MixedKernel", "dual_copy", "alloc_l1", "alloc_l0c", "SimdVF", "gemm")
    if any(not hasattr(T, name) for name in required):
        return False
    if not hasattr(S, "vcvt"):
        return False
    try:
        return "clear_accum" in inspect.signature(T.gemm).parameters
    except (TypeError, ValueError):
        return False


def clear_tilelang_availability_cache() -> None:
    """Clear cached filesystem and runtime API probes (useful in tests or post-install checks)."""
    _tilelang_arch35_toolchain_ready.cache_clear()
    _tilelang_arch35_api_ready.cache_clear()
    _tilelang_npuir_toolchain_ready.cache_clear()


def tilelang_available() -> bool:
    """Return True when TileLang-Ascend and its CANN 9.2+ toolchain are ready (arch35).

    Performs pure filesystem/spec checks without importing ``tilelang`` so
    operator discovery keeps zero import side effects. Returns ``False`` when
    ``SGL_NPU_DISABLE_TILELANG=1`` (affecting ``impl="auto"`` dispatch; explicit
    ``impl="tilelang"`` bypasses this check).
    """
    if _tilelang_disabled_by_env():
        return False
    return _tilelang_arch35_toolchain_ready()


def tilelang_arch35_api_ready() -> bool:
    """Return True when TileLang-Ascend is available and exposes required arch35 APIs.

    Called lazily during ``impl="auto"`` dispatch (never at module import time)
    so older ``tilelang-ascend`` builds lacking ``MixedKernel``, ``dual_copy``,
    ``alloc_l1``/``alloc_l0c``, ``SimdVF``, ``gemm(clear_accum=...)``, or
    ``simd.vcvt`` fall back to Triton instead of raising on the first call.
    """
    if not tilelang_available():
        return False
    return _tilelang_arch35_api_ready()


def tilelang_npuir_available() -> bool:
    """Return True when tilelang-mlir-ascend (``target="npuir"``) is ready (arch22).

    Performs pure filesystem/spec checks without importing ``tilelang`` so
    operator discovery keeps zero import side effects. Returns ``False`` when
    ``SGL_NPU_DISABLE_TILELANG=1`` (affecting ``impl="auto"`` dispatch).
    """
    if _tilelang_disabled_by_env():
        return False
    return _tilelang_npuir_toolchain_ready()


def tilelang_available_for_generation(generation: Generation | None = None) -> bool:
    """Return True when the matching TileLang backend is ready for ``generation``."""
    if _tilelang_disabled_by_env():
        return False
    if generation is None:
        try:
            generation = get_hardware().generation
        except Exception:
            return False
    if generation is Generation.ARCH35:
        return tilelang_available()
    if generation is Generation.ARCH22:
        return tilelang_npuir_available()
    return False
