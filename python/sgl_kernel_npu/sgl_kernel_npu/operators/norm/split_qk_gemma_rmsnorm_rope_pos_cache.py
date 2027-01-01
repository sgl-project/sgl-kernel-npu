"""Public A5 API for packed index Q/K normalization and indexed RoPE."""

import math

import torch

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_OP_NAME = "norm.split_qk_gemma_rmsnorm_rope_pos_cache"
_ONLY_A5 = {Generation.ARCH35}
_triton_fn = None
_torch_native_fn = None


@register_impl(_OP_NAME, "auto", supported_generations=_ONLY_A5)
@register_impl(_OP_NAME, "triton", supported_generations=_ONLY_A5)
def _triton_impl(*args):
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.norm.split_qk_gemma_rmsnorm_rope_pos_cache import (
            split_qk_gemma_rmsnorm_rope_pos_cache,
        )

        _triton_fn = split_qk_gemma_rmsnorm_rope_pos_cache
    return _triton_fn(*args)


@register_impl(_OP_NAME, "torch_native", supported_generations=_ONLY_A5)
def _torch_native_impl(*args):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.norm.split_qk_gemma_rmsnorm_rope_pos_cache import (
            split_qk_gemma_rmsnorm_rope_pos_cache,
        )

        _torch_native_fn = split_qk_gemma_rmsnorm_rope_pos_cache
    return _torch_native_fn(*args)


def _validate_tensor(tensor, name, shape, dtype, device=None):
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if tensor.ndim != len(shape) or any(
        expected is not None and actual != expected
        for actual, expected in zip(tensor.shape, shape)
    ):
        raise ValueError(f"{name} must have shape {shape}, got {tuple(tensor.shape)}")
    if tensor.dtype != dtype:
        raise TypeError(f"{name} must use {dtype}, got {tensor.dtype}")
    if not tensor.is_contiguous():
        raise RuntimeError(f"{name} must be contiguous")
    if device is not None and tensor.device != device:
        raise ValueError(f"{name} must be on {device}, got {tensor.device}")


@register_operator(_OP_NAME)
def split_qk_gemma_rmsnorm_rope_pos_cache(
    input_tensor,
    positions,
    cos_sin_cache,
    q_weight,
    k_weight,
    eps,
    *,
    impl="auto",
):
    """Normalize packed 128D index Q/K and apply indexed 64D NeoX RoPE.

    ``input_tensor`` is contiguous BF16 ``[N, 256]`` containing one 128D Q
    and one 128D K per row. ``cos_sin_cache`` is BF16 ``[max_seq, 64]`` with
    packed ``[cos32 | sin32]`` rows. Positions are clamped on-device. The Q
    and K weights are direct Gemma multipliers; the operator does not add one.

    This operator supports arch35 only. ``auto`` selects ``triton``;
    ``torch_native`` selects the independent PyTorch reference.

    Args:
        input_tensor: Contiguous BF16 NPU tensor of shape ``[N, 256]`` with
            positive even N, packed as one 128D Q followed by one 128D K.
        positions: Contiguous int32/int64 NPU tensor of shape ``[N]``. Values
            are clamped to the cache range on-device.
        cos_sin_cache: Non-empty contiguous BF16 NPU tensor of shape
            ``[max_seq, 64]``, packed as ``[cos32 | sin32]``.
        q_weight: Contiguous BF16 NPU tensor of shape ``[128]`` containing the
            direct Q Gemma multiplier.
        k_weight: Contiguous BF16 NPU tensor of shape ``[128]`` containing the
            direct K Gemma multiplier.
        eps: Finite positive Python int or float used by RMSNorm.
        impl: Keyword-only implementation name: ``auto``, ``triton``, or
            ``torch_native``.

    Returns:
        A tuple of new contiguous BF16 Q and K tensors, each shaped
        ``[N, 128]`` on the input NPU.
    """
    if not isinstance(input_tensor, torch.Tensor):
        raise TypeError("input_tensor must be a torch.Tensor")
    if input_tensor.ndim != 2 or input_tensor.shape[1] != 256:
        raise ValueError(
            "input_tensor must have shape [N, 256], " f"got {tuple(input_tensor.shape)}"
        )
    rows = input_tensor.shape[0]
    if rows <= 0 or rows % 2 != 0:
        raise ValueError(
            f"input_tensor rows must be a positive even number, got {rows}"
        )
    if input_tensor.dtype != torch.bfloat16:
        raise TypeError(f"input_tensor must use bfloat16, got {input_tensor.dtype}")
    if input_tensor.device.type != "npu":
        raise ValueError(f"input_tensor must be on an NPU, got {input_tensor.device}")
    if not input_tensor.is_contiguous():
        raise RuntimeError("input_tensor must be contiguous")

    if not isinstance(positions, torch.Tensor):
        raise TypeError("positions must be a torch.Tensor")
    if positions.shape != (rows,):
        raise ValueError(
            f"positions must have shape [{rows}], got {tuple(positions.shape)}"
        )
    if positions.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"positions must use int32 or int64, got {positions.dtype}")
    if not positions.is_contiguous():
        raise RuntimeError("positions must be contiguous")
    if positions.device != input_tensor.device:
        raise ValueError("positions and input_tensor must be on the same device")

    if not isinstance(cos_sin_cache, torch.Tensor):
        raise TypeError("cos_sin_cache must be a torch.Tensor")
    if (
        cos_sin_cache.ndim != 2
        or cos_sin_cache.shape[0] <= 0
        or cos_sin_cache.shape[1] != 64
    ):
        raise ValueError(
            "cos_sin_cache must have shape [positive max_seq, 64], "
            f"got {tuple(cos_sin_cache.shape)}"
        )
    if cos_sin_cache.dtype != torch.bfloat16:
        raise TypeError(f"cos_sin_cache must use bfloat16, got {cos_sin_cache.dtype}")
    if not cos_sin_cache.is_contiguous():
        raise RuntimeError("cos_sin_cache must be contiguous")
    if cos_sin_cache.device != input_tensor.device:
        raise ValueError("cos_sin_cache and input_tensor must be on the same device")

    for weight, name in ((q_weight, "q_weight"), (k_weight, "k_weight")):
        _validate_tensor(
            weight,
            name,
            (128,),
            torch.bfloat16,
            device=input_tensor.device,
        )
    if (
        isinstance(eps, bool)
        or not isinstance(eps, (int, float))
        or not math.isfinite(eps)
        or eps <= 0
    ):
        raise ValueError(f"eps must be a finite positive Python number, got {eps!r}")
    return get_impl_by_name(_OP_NAME, impl)(
        input_tensor,
        positions,
        cos_sin_cache,
        q_weight,
        k_weight,
        eps,
    )
