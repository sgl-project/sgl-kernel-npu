# -*- coding: utf-8 -*-
"""Tests for the unified sgl_kernel_npu logging module (CPU-only, no NPU needed)."""

import importlib.util
import logging
import os
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

import pytest

# Load the logging module directly from source without importing
# sgl_kernel_npu/__init__.py (which requires the compiled NPU library) and
# without colliding with tests/python/sgl_kernel_npu/utils.py.
_LOG_SRC = (Path(__file__).resolve().parents[3] / "python" / "sgl_kernel_npu"
            / "sgl_kernel_npu" / "utils" / "logging.py")
_spec = importlib.util.spec_from_file_location("sgl_kernel_npu_utils_logging", _LOG_SRC)
sklogging = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = sklogging
_spec.loader.exec_module(sklogging)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for key in list(os.environ):
        if key.startswith("SGL_KERNEL_NPU_LOG_"):
            monkeypatch.delenv(key, raising=False)
    yield
    sklogging.configure_logger()


def _handlers(logger):
    return list(logger.handlers)


def test_default_console_handler(monkeypatch):
    monkeypatch.setenv("SGL_KERNEL_NPU_LOG_LEVEL", "WARNING")
    logger = sklogging.configure_logger(name="sgl_kernel_npu_test_default")
    assert logger.level == logging.WARNING
    assert len(_handlers(logger)) == 1
    assert isinstance(_handlers(logger)[0], logging.StreamHandler)
    assert not isinstance(_handlers(logger)[0], logging.FileHandler)


def test_reconfigure_does_not_duplicate_handlers():
    name = "sgl_kernel_npu_test_reconfig"
    sklogging.configure_logger(name=name)
    sklogging.configure_logger(name=name)
    sklogging.configure_logger(name=name)
    assert len(_handlers(logging.getLogger(name))) == 1


def test_file_output_and_rotation(tmp_path, monkeypatch):
    monkeypatch.setenv("SGL_KERNEL_NPU_LOG_TO_FILE", "1")
    monkeypatch.setenv("SGL_KERNEL_NPU_LOG_STDOUT", "0")
    monkeypatch.setenv("SGL_KERNEL_NPU_LOG_DIR", str(tmp_path))
    monkeypatch.setenv("SGL_KERNEL_NPU_LOG_FILE", "ops.log")
    monkeypatch.setenv("SGL_KERNEL_NPU_LOG_MAX_BYTES", "512")
    monkeypatch.setenv("SGL_KERNEL_NPU_LOG_BACKUP_COUNT", "2")
    logger = sklogging.configure_logger(name="sgl_kernel_npu_test_file")
    handlers = _handlers(logger)
    assert len(handlers) == 1
    assert isinstance(handlers[0], RotatingFileHandler)
    assert handlers[0].maxBytes == 512
    assert handlers[0].backupCount == 2

    for i in range(40):
        logger.info("operator step %d payload=%s", i, "x" * 40)

    log_file = tmp_path / "ops.log"
    assert log_file.is_file()
    assert "operator step 39" in log_file.read_text(encoding="utf-8")
    assert (tmp_path / "ops.log.1").is_file()


def test_disable_logger(monkeypatch):
    monkeypatch.setenv("SGL_KERNEL_NPU_LOG_DISABLE", "1")
    logger = sklogging.configure_logger(name="sgl_kernel_npu_test_disable")
    assert logger.disabled is True
    assert _handlers(logger) == []


def test_verbose_format(monkeypatch):
    monkeypatch.setenv("SGL_KERNEL_NPU_LOG_VERBOSE", "1")
    logger = sklogging.configure_logger(name="sgl_kernel_npu_test_verbose")
    fmt = _handlers(logger)[0].formatter._fmt
    assert "%(process)d" in fmt
    assert "%(filename)s:%(lineno)d" in fmt


def test_get_logger_hierarchy():
    child = sklogging.get_logger("activation.swiglu")
    assert child.name == "sgl_kernel_npu.activation.swiglu"
    assert sklogging.get_logger() is logging.getLogger("sgl_kernel_npu")


def test_log_call_success_and_return_value(caplog):
    log = logging.getLogger("sgl_kernel_npu_test_decorator")

    @sklogging.log_call(logger=log, label="fake_op")
    def add(a, b):
        return a + b

    with caplog.at_level(logging.DEBUG, logger=log.name):
        assert add(2, 3) == 5
    messages = [r.message for r in caplog.records]
    assert any("op=fake_op start" in m for m in messages)
    assert any("op=fake_op done in" in m for m in messages)


def test_log_call_exception(caplog):
    log = logging.getLogger("sgl_kernel_npu_test_decorator_err")

    @sklogging.log_call(logger=log)
    def boom():
        raise ValueError("invalid shape")

    with caplog.at_level(logging.DEBUG, logger=log.name):
        with pytest.raises(ValueError, match="invalid shape"):
            boom()
    assert any("failed after" in r.message and r.exc_info for r in caplog.records)


def test_invalid_env_values_fall_back(monkeypatch):
    monkeypatch.setenv("SGL_KERNEL_NPU_LOG_LEVEL", "NOT_A_LEVEL")
    monkeypatch.setenv("SGL_KERNEL_NPU_LOG_MAX_BYTES", "-10")
    monkeypatch.setenv("SGL_KERNEL_NPU_LOG_BACKUP_COUNT", "abc")
    logger = sklogging.configure_logger(name="sgl_kernel_npu_test_invalid")
    assert logger.level == logging.INFO


def test_install_operator_hooks(caplog):
    import types
    pkg = types.ModuleType("sgl_kernel_npu")
    op_mod = types.ModuleType("sgl_kernel_npu.fake_op")
    op_mod.__dict__["__name__"] = "sgl_kernel_npu.fake_op"

    def fake_add(a, b):
        return a + b

    fake_add.__module__ = "sgl_kernel_npu.fake_op"
    op_mod.fake_add = fake_add
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setitem(sys.modules, "sgl_kernel_npu", pkg)
    monkeypatch.setitem(sys.modules, "sgl_kernel_npu.fake_op", op_mod)
    try:
        log = logging.getLogger("sgl_kernel_npu.fake_op")
        with caplog.at_level(logging.DEBUG, logger="sgl_kernel_npu"):
            assert sklogging.install_operator_hooks(root=pkg) == 1
            assert op_mod.fake_add(2, 3) == 5
            # Idempotent: second call must not re-wrap.
            assert sklogging.install_operator_hooks(root=pkg) == 0
        assert any("op=fake_add start" in r.message for r in caplog.records)
        assert any("op=fake_add done in" in r.message for r in caplog.records)
    finally:
        monkeypatch.undo()


def test_log_call_default_level_is_zero_overhead(caplog):
    """Default DEBUG-disabled path must not call time.perf_counter or log."""
    log = logging.getLogger("sgl_kernel_npu_test_zero_overhead")
    log.setLevel(logging.WARNING)

    @sklogging.log_call(logger=log, level=logging.DEBUG, label="hot_op")
    def hot(a, b):
        return a * b

    with caplog.at_level(logging.WARNING, logger=log.name):
        assert hot(3, 4) == 12
    assert caplog.records == []


def test_file_handler_failure_does_not_crash(tmp_path, monkeypatch):
    monkeypatch.setenv("SGL_KERNEL_NPU_LOG_TO_FILE", "1")
    monkeypatch.setenv("SGL_KERNEL_NPU_LOG_DIR", str(tmp_path / "missing" / "nested"))
    monkeypatch.setenv("SGL_KERNEL_NPU_LOG_FILE", "x.log")
    # Make directory creation fail by pointing at a regular file as parent.
    blocker = tmp_path / "blocker"
    blocker.write_text("x", encoding="utf-8")
    monkeypatch.setenv("SGL_KERNEL_NPU_LOG_DIR", str(blocker / "child"))
    logger = sklogging.configure_logger(name="sgl_kernel_npu_test_bad_dir")
    assert logger is not None
