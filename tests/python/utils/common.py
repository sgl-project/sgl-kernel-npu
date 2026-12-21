"""Shared implementation selection, checks and executor construction."""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial

import pytest

_IMPL_PAIR = ContextVar("test_impl_pair", default=("auto", "torch_native"))
_SKIP_ACC_CHECK = ContextVar("skip_accuracy_check", default=None)


def get_skip_acc_check():
    """Return the CLI override, or None when it was not provided."""
    return _SKIP_ACC_CHECK.get()


def get_test_impls():
    """Read the current test's implementation choices."""
    return _IMPL_PAIR.get()


def make_executor(
    operator,
    args=(),
    *,
    kwargs=None,
    impl=None,
    impl_ref=None,
    accuracy_checked=False,
):
    """Bind inputs and implementation metadata without executing the operator.

    Omitted implementation names use the current test configuration. Inputs are
    retained by reference, not copied or refreshed. This helper does not resolve
    registry entries or perform accuracy checks. Set accuracy_checked=True only
    after a successful manual comparison of these inputs and implementations.
    """
    if not isinstance(accuracy_checked, bool):
        raise TypeError("accuracy_checked must be bool")
    if impl is None or impl_ref is None:
        default_impl, default_impl_ref = get_test_impls()
        if impl is None:
            impl = default_impl
        if impl_ref is None:
            impl_ref = default_impl_ref
    kwargs = dict(kwargs or {})
    if "impl" in kwargs:
        raise ValueError(
            "Select impl via check_accuracy or make_executor or test configuration, "
            "not operator kwargs"
        )
    executor = partial(operator, *tuple(args), **kwargs, impl=impl)
    executor.impl = impl
    executor.impl_ref = impl_ref
    executor.accuracy_checked = accuracy_checked
    return executor


@contextmanager
def use_impls(impl, impl_ref, *, skip_acc_check=None):
    """Scope settings to one test and restore them even if the test fails."""
    token = _IMPL_PAIR.set((impl, impl_ref))
    skip_token = _SKIP_ACC_CHECK.set(skip_acc_check)
    try:
        yield
    finally:
        _SKIP_ACC_CHECK.reset(skip_token)
        _IMPL_PAIR.reset(token)


def require_distinct_impls(operator, impl, impl_ref):
    """Reject unknown names and aliases of the same registered entry point."""
    from sgl_kernel_npu.operators.utils.registry import (
        UnsupportedGenerationError,
        get_impl,
    )

    try:
        actual_entry = get_impl(operator, impl)
    except UnsupportedGenerationError as error:
        # Skip before resolving the reference: both sides may be unavailable
        # when the whole operator targets another generation.
        import pytest

        pytest.skip(str(error))
    comparison_entry = get_impl(operator, impl_ref)
    if actual_entry is comparison_entry:
        raise ValueError(
            f"{operator!r}: {impl!r} and {impl_ref!r} resolve to the "
            "same registered entry; choose two different implementations"
        )


def require_test_impl(operator, impl):
    """Resolve only the DUT when accuracy comparison is disabled."""
    from sgl_kernel_npu.operators.utils.registry import (
        UnsupportedGenerationError,
        get_impl,
    )

    try:
        return get_impl(operator, impl)
    except UnsupportedGenerationError as error:
        import pytest

        pytest.skip(str(error))


def triton_at_least(major, minor):
    """Return whether the installed Triton-Ascend is at least ``major.minor``.

    Triton-Ascend ships with the CANN release (3.2.2 with CANN 9.1.0, 3.6 with
    CANN 9.2.0). Unknown version strings are treated as supported so tests are
    never skipped silently.
    """
    try:
        import triton
    except ImportError:
        return True

    try:
        parts = triton.__version__.split(".")
        return (int(parts[0]), int(parts[1])) >= (major, minor)
    except (AttributeError, IndexError, ValueError):
        return True


def skip_unless_triton_at_least(major, minor, reason):
    """Pytest skip mark for cases that need a newer Triton-Ascend."""
    return pytest.mark.skipif(not triton_at_least(major, minor), reason=reason)


def _tilelang_ready_for_active_generation(expected_generation):
    """Return True when the active NPU matches ``expected_generation`` and its TileLang backend is ready."""
    from sgl_kernel_npu.operators.utils.generation import get_hardware
    from sgl_kernel_npu.operators.utils.tilelang_utils import (
        tilelang_available_for_generation,
    )

    try:
        active_generation = get_hardware().generation
    except Exception:
        return False
    return (
        active_generation is expected_generation
        and tilelang_available_for_generation(expected_generation)
    )


def skip_unless_tilelang_available(
    reason="Requires Ascend 950 (arch35) TileLang-Ascend with CANN 9.2+ toolchain",
):
    """Pytest skip mark for cases requiring the arch35 TileLang-Ascend backend."""
    from sgl_kernel_npu.operators.utils.generation import Generation

    return pytest.mark.skipif(
        not _tilelang_ready_for_active_generation(Generation.ARCH35),
        reason=reason,
    )


def skip_unless_tilelang_npuir_available(
    reason='Requires Ascend 910B/A2/A3 (arch22) tilelang-mlir-ascend (target="npuir")',
):
    """Pytest skip mark for cases requiring the arch22 TileLang NPUIR backend."""
    from sgl_kernel_npu.operators.utils.generation import Generation

    return pytest.mark.skipif(
        not _tilelang_ready_for_active_generation(Generation.ARCH22),
        reason=reason,
    )
