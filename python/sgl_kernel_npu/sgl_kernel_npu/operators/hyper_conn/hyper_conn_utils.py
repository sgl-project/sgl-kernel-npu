"""Shared input-validation helpers for hyper_conn operators."""

import math

import torch


def require_tensor(name, value):
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(value).__name__}.")
    return value


def require_contiguous(name, value):
    if not value.is_contiguous():
        raise ValueError(f"{name} must be contiguous.")


def require_float(name, value, *, positive=False, nonnegative=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a float, got {type(value).__name__}.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    if positive and result <= 0.0:
        raise ValueError(f"{name} must be positive, got {value!r}.")
    if nonnegative and result < 0.0:
        raise ValueError(f"{name} must be non-negative, got {value!r}.")
    return result
