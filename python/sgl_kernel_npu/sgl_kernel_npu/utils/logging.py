# -*- coding: utf-8 -*-
"""Unified logging for sgl_kernel_npu.

The kernel package previously relied on ``torch_check``-style exception
printing only: there was no ordinary log output, no file sink, and no log
rotation. This module provides a single logger shared by all operators with:

* console output (stdout, configurable)
* file output with size-based rotation (``RotatingFileHandler``)
* level / format / verbose controls via environment variables
* a ``log_call`` decorator that records operator entry, elapsed time and
  failures without changing operator signatures or return values

Environment variables (all optional):
    SGL_KERNEL_NPU_LOG_LEVEL        DEBUG/INFO/WARNING/ERROR/CRITICAL (default INFO)
    SGL_KERNEL_NPU_LOG_STDOUT       1/0 (default 1)
    SGL_KERNEL_NPU_LOG_TO_FILE      1/0 (default 0)
    SGL_KERNEL_NPU_LOG_DIR          directory for log files (default ~/.sgl_kernel_npu/log)
    SGL_KERNEL_NPU_LOG_FILE         log file name (default sgl_kernel_npu.log)
    SGL_KERNEL_NPU_LOG_MAX_BYTES    rotation threshold in bytes (default 10 MiB)
    SGL_KERNEL_NPU_LOG_BACKUP_COUNT rotated file count (default 5)
    SGL_KERNEL_NPU_LOG_VERBOSE      1/0, include pid/tid/file:line (default 0)
    SGL_KERNEL_NPU_LOG_DISABLE      1/0, disable the logger entirely (default 0)
"""

import functools
import logging
import os
import sys
import threading
import time
from logging.handlers import RotatingFileHandler

LOGGER_NAME = "sgl_kernel_npu"
DEFAULT_LOG_DIR = os.path.join("~", ".sgl_kernel_npu", "log")
DEFAULT_LOG_FILE = "sgl_kernel_npu.log"
DEFAULT_MAX_BYTES = 10 * 1024 * 1024
DEFAULT_BACKUP_COUNT = 5

TRUE_VALUES = frozenset({"1", "true", "yes", "on", "y"})

_lock = threading.RLock()


def _env_bool(name, default):
    value = os.environ.get(name)
    if value is None or not value.strip():
        return default
    return value.strip().lower() in TRUE_VALUES


def _env_int(name, default, minimum=1):
    value = os.environ.get(name)
    if value is None or not value.strip():
        return default
    try:
        parsed = int(value)
    except ValueError:
        return default
    return parsed if parsed >= minimum else default


def _env_level(name, default="INFO"):
    value = os.environ.get(name, "").strip().upper()
    numeric = logging.getLevelName(value)
    return numeric if isinstance(numeric, int) else getattr(logging, default)


def _formatter(verbose=False):
    if verbose:
        return logging.Formatter(
            "%(asctime)s [%(process)d] [%(thread)d] [%(name)s] "
            "[%(levelname)s] %(filename)s:%(lineno)d: %(message)s"
        )
    return logging.Formatter(
        "%(asctime)s [%(name)s] [%(levelname)s]: %(message)s"
    )


def configure_logger(name=LOGGER_NAME):
    """(Re)configure the shared logger from the current environment.

    Calling this repeatedly is safe: handlers are removed before being
    re-created, so repeated imports or reconfiguration cannot duplicate log
    lines.
    """
    logger = logging.getLogger(name)
    with _lock:
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
            try:
                handler.close()
            except Exception:
                pass

        level = _env_level("SGL_KERNEL_NPU_LOG_LEVEL")
        logger.setLevel(level)
        # Propagate to the host application's root logger by default so that
        # frameworks such as SGLang can capture operator logs.
        logger.propagate = _env_bool("SGL_KERNEL_NPU_LOG_PROPAGATE", True)
        logger.disabled = _env_bool("SGL_KERNEL_NPU_LOG_DISABLE", False)
        if logger.disabled:
            return logger

        verbose = _env_bool("SGL_KERNEL_NPU_LOG_VERBOSE", False)
        fmt = _formatter(verbose)

        if _env_bool("SGL_KERNEL_NPU_LOG_STDOUT", True):
            stream = logging.StreamHandler(stream=sys.stdout)
            stream.setLevel(level)
            stream.setFormatter(fmt)
            logger.addHandler(stream)

        if _env_bool("SGL_KERNEL_NPU_LOG_TO_FILE", False):
            log_dir = os.path.expanduser(
                os.environ.get("SGL_KERNEL_NPU_LOG_DIR") or DEFAULT_LOG_DIR
            )
            log_file = os.environ.get("SGL_KERNEL_NPU_LOG_FILE") or DEFAULT_LOG_FILE
            # Only accept a plain file name to prevent path traversal.
            log_file = os.path.basename(log_file)
            try:
                os.makedirs(log_dir, exist_ok=True)
                file_handler = RotatingFileHandler(
                    os.path.join(log_dir, log_file),
                    maxBytes=_env_int("SGL_KERNEL_NPU_LOG_MAX_BYTES", DEFAULT_MAX_BYTES),
                    backupCount=_env_int("SGL_KERNEL_NPU_LOG_BACKUP_COUNT",
                                         DEFAULT_BACKUP_COUNT, minimum=0),
                    encoding="utf-8",
                )
                file_handler.setLevel(level)
                file_handler.setFormatter(fmt)
                logger.addHandler(file_handler)
            except OSError:
                # Logging must never make an operator fail to import.
                try:
                    logger.removeHandler(file_handler)
                except (NameError, UnboundLocalError):
                    pass
                logger.warning("Cannot open sgl_kernel_npu log file in %s", log_dir)
    return logger


def get_logger(name=None):
    """Return the shared logger, or a child logger for a specific operator."""
    if not name or name == LOGGER_NAME:
        return logging.getLogger(LOGGER_NAME)
    return logging.getLogger("%s.%s" % (LOGGER_NAME, name))


def log_call(logger=None, level=logging.DEBUG, label=None):
    """Decorate an operator function to emit entry, timing and failure logs.

    The decorator never alters arguments or return values. Exceptions are
    logged with ``exc_info=True`` and re-raised unchanged.
    """
    def decorator(func):
        log = logger or get_logger(func.__module__)
        op_name = label or func.__qualname__

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            # Zero-overhead default: when the level is disabled, bypass timing,
            # formatting and any allocation entirely.
            if not log.isEnabledFor(level):
                return func(*args, **kwargs)
            start = time.perf_counter()
            log.log(level, "op=%s start", op_name)
            try:
                result = func(*args, **kwargs)
            except Exception:
                log.error("op=%s failed after %.3fms", op_name,
                          (time.perf_counter() - start) * 1000.0, exc_info=True)
                raise
            log.log(level, "op=%s done in %.3fms", op_name,
                    (time.perf_counter() - start) * 1000.0)
            return result

        return wrapper
    return decorator


def install_operator_hooks(root=None, level=logging.DEBUG):
    """Adapt every existing operator in ``sgl_kernel_npu`` with key logging.

    Instead of editing hundreds of operator files, this walks all imported
    ``sgl_kernel_npu.*`` submodules and wraps public non-kernel callables with
    :func:`log_call`. Operators that are imported later are covered when this
    function is called again (already-wrapped functions carry ``__logged_by__``
    and are skipped).

    Returns the number of functions newly instrumented.
    """
    import inspect
    import types

    if root is None:
        root = sys.modules.get("sgl_kernel_npu")
    if root is None:
        return 0

    count = 0
    root_name = getattr(root, "__name__", "sgl_kernel_npu")
    for mod_name, module in list(sys.modules.items()):
        if not (mod_name == root_name or mod_name.startswith(root_name + ".")):
            continue
        if not isinstance(module, types.ModuleType):
            continue
        for attr_name, obj in list(vars(module).items()):
            if attr_name.startswith("_") or not callable(obj):
                continue
            if getattr(obj, "__logged_by__", None) == LOGGER_NAME:
                continue
            if not (inspect.isfunction(obj) or inspect.ismethod(obj)):
                continue
            # Skip Triton @jit kernels and classes; only wrap Python entry points.
            if not getattr(obj, "__module__", "").startswith(root_name):
                continue
            if getattr(obj, "__name__", "") == "<lambda>":
                continue
            try:
                wrapped = log_call(level=level, label=attr_name)(obj)
                wrapped.__logged_by__ = LOGGER_NAME
                setattr(module, attr_name, wrapped)
                count += 1
            except (AttributeError, TypeError):
                continue
    return count


logger = configure_logger()

__all__ = [
    "LOGGER_NAME", "DEFAULT_LOG_DIR", "DEFAULT_LOG_FILE",
    "DEFAULT_MAX_BYTES", "DEFAULT_BACKUP_COUNT",
    "configure_logger", "get_logger", "log_call", "install_operator_hooks", "logger",
]
