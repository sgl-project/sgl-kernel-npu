"""Row-wise top-k selection backed by DeepSelect on NPU arch35."""

from __future__ import annotations

from functools import cache

import torch

from ..._dep_check import _parse_pep440
from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_OP = "sample.radix_topk"
_ARCH35 = {Generation.ARCH35}
_MAX_DEEPSELECT_K = 4096
_MAX_DEEPSELECT_VOCAB = 2**21
_MIN_DEEPSELECT_VERSION = "1.1.0"
_MIN_DEEPSELECT_KEY = _parse_pep440(_MIN_DEEPSELECT_VERSION)[1]

_torch_native_fn = None


def _is_supported_deepselect_version(version: object) -> bool:
    if not isinstance(version, str):
        return False
    parsed = _parse_pep440(version)
    if parsed is None:
        return False
    _, key = parsed
    # key layout from _dep_check._parse_pep440:
    # (epoch, norm_release, primary, pre_rank, pre_num, post_flag, post_num, dev_flag, dev_num)
    # primary < 0 rejects pre-release (-1) and dev (-2); dev_flag != 0 rejects post.dev (-1).
    return key[2] >= 0 and key[7] == 0 and key >= _MIN_DEEPSELECT_KEY


@cache
def _get_deep_select():
    """Lazily import DeepSelect and require a stable >= 1.1.0 release."""
    try:
        import deep_select
    except (ImportError, OSError, RuntimeError):
        return None
    # FP32 + sorted + int64 indices support was added in DeepSelect 1.1.0;
    # older 1.0.0 builds expose topk/get_stride_requirement but reject FP32 in C++.
    if not _is_supported_deepselect_version(getattr(deep_select, "__version__", None)):
        return None
    return deep_select


def _run_deepselect(
    deep_select,
    scores: torch.Tensor,
    k: int,
    *,
    sorted: bool,
    input_alignment: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    vocab_size = scores.shape[-1]
    elem_size = scores.element_size()
    if (
        scores.stride(1) != 1
        or scores.stride(0) * elem_size % input_alignment
        or scores.data_ptr() % input_alignment
    ):
        scores = scores.contiguous()
    values, indices = deep_select.topk(
        scores,
        k,
        sorted=sorted,
        indices_type=torch.int64,
        abort_when_nan_found=False,
    )
    # On rows containing NaN (e.g. a +inf or all -inf logit row after log_softmax,
    # where every element becomes NaN), DeepSelect writes 0x3F3F3F3F into output_idx
    # instead of trapping. A single in-place clamp keeps every index within
    # [0, vocab_size - 1] with zero host sync and leaves valid rows untouched.
    indices.clamp_(max=vocab_size - 1)
    return values, indices


@register_impl(_OP, "torch_native")
@register_impl(_OP, "auto", excluded_generations=_ARCH35)
def _torch_native_impl(
    scores: torch.Tensor, k: int, *, sorted: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.sample.radix_topk import (
            radix_topk as torch_native_radix_topk,
        )

        _torch_native_fn = torch_native_radix_topk
    return _torch_native_fn(scores, k, sorted=sorted)


@register_impl(_OP, "deepselect", supported_generations=_ARCH35)
def _deepselect_impl(
    scores: torch.Tensor, k: int, *, sorted: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    if scores.device.type != "npu":
        raise ValueError(
            f"deepselect impl requires an NPU tensor, got device={scores.device}"
        )
    if scores.ndim != 2 or scores.dtype != torch.float32:
        raise ValueError(
            f"deepselect impl requires a 2D float32 tensor, got shape={tuple(scores.shape)} dtype={scores.dtype}"
        )
    if scores.numel() == 0:
        raise ValueError("deepselect impl requires a non-empty tensor")
    vocab_size = scores.shape[-1]
    if not (0 < k <= min(_MAX_DEEPSELECT_K, vocab_size)):
        raise ValueError(
            f"deepselect impl requires 0 < k <= min({_MAX_DEEPSELECT_K}, {vocab_size}), got k={k}"
        )
    if vocab_size >= _MAX_DEEPSELECT_VOCAB:
        raise ValueError(
            f"deepselect impl requires vocab_size < {_MAX_DEEPSELECT_VOCAB}, got {vocab_size}"
        )
    deep_select = _get_deep_select()
    if deep_select is None:
        raise RuntimeError(
            f"deepselect impl requires deep_select >= {_MIN_DEEPSELECT_VERSION}"
        )
    input_alignment, _ = deep_select.get_stride_requirement()
    if vocab_size * scores.element_size() % input_alignment:
        raise ValueError(
            f"deepselect impl requires row byte width ({vocab_size * scores.element_size()}) "
            f"to be a multiple of {input_alignment}"
        )
    return _run_deepselect(
        deep_select, scores, k, sorted=sorted, input_alignment=input_alignment
    )


@register_impl(_OP, "auto", supported_generations=_ARCH35)
def _auto_arch35_impl(
    scores: torch.Tensor, k: int, *, sorted: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        scores.device.type != "npu"
        or scores.dtype != torch.float32
        or scores.ndim != 2
        or scores.numel() == 0
    ):
        return _torch_native_impl(scores, k, sorted=sorted)
    vocab_size = scores.shape[-1]
    if not (
        0 < k <= min(_MAX_DEEPSELECT_K, vocab_size)
        and vocab_size < _MAX_DEEPSELECT_VOCAB
    ):
        return _torch_native_impl(scores, k, sorted=sorted)
    deep_select = _get_deep_select()
    if deep_select is None:
        return _torch_native_impl(scores, k, sorted=sorted)
    input_alignment, _ = deep_select.get_stride_requirement()
    if vocab_size * scores.element_size() % input_alignment:
        return _torch_native_impl(scores, k, sorted=sorted)
    return _run_deepselect(
        deep_select, scores, k, sorted=sorted, input_alignment=input_alignment
    )


@register_operator(_OP)
def radix_topk(
    scores: torch.Tensor,
    k: int,
    *,
    sorted: bool = True,
    impl: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the ``k`` largest values and int64 indices per row of ``scores``.

    Args:
        scores: Input score tensor, typically float32 ``[R, V]`` on NPU.
        k: Number of top entries to select along the last dimension.
        sorted: Whether returned values per row are sorted descending.
        impl: Backend implementation (``"auto"``, ``"deepselect"``, or
            ``"torch_native"``). On NPU arch35, ``"auto"`` dispatches to
            DeepSelect for compatible 2D FP32 inputs when ``deep_select >= 1.1.0``
            is installed and falls back to ``torch_native`` otherwise.
            ``"deepselect"`` enforces all DeepSelect constraints strictly.

    Returns:
        Tuple ``(values, indices)`` with shape ``(..., k)``, where ``values``
        matches ``scores.dtype`` and ``indices`` has dtype ``torch.int64``.
        Tie-breaking order under DeepSelect may differ from ``torch.topk`` while
        returning bit-exact values. Rows containing ``NaN`` preserve ``NaN``
        values and clamp output indices into ``[0, V - 1]`` without host sync.
    """
    if k < 0:
        raise ValueError(f"k must be non-negative, got {k}")
    return get_impl_by_name(_OP, impl)(scores, k, sorted=sorted)
