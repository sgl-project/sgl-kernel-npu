"""Check LPLB dispatch across CANN releases without launching Triton kernels."""

from importlib import import_module
from unittest.mock import Mock

import pytest


@pytest.mark.parametrize("op_name", ["dispatch_probability", "solve_ipm"])
@pytest.mark.parametrize(
    "version, supports_cann920",
    [
        ("9.1.9", False),
        ("9.2.0", True),
        ("9.2.1", True),
        ("9.3.0", True),
        ("9.10.0", True),
        ("10.0.0", True),
    ],
)
def test_lplb_cann_routing(monkeypatch, op_name, version, supports_cann920):
    module = import_module(f"sgl_kernel_npu.operators.moe.lplb.{op_name}")
    operator = getattr(module, op_name)
    args = (object(), object(), object())
    legacy = Mock()
    cann920 = Mock()
    monkeypatch.setattr(module, "detect_cann_version", lambda: version)
    monkeypatch.setattr(module, "_triton_fn", legacy)
    monkeypatch.setattr(module, "_triton_cann920_fn", cann920)

    expected = cann920 if supports_cann920 else legacy
    assert operator(*args) is expected.return_value
    expected.assert_called_once()

    if supports_cann920:
        assert operator(*args, impl="triton_cann920") is cann920.return_value
        assert cann920.call_count == 2
    else:
        with pytest.raises(RuntimeError, match="requires CANN"):
            operator(*args, impl="triton_cann920")
        cann920.assert_not_called()
