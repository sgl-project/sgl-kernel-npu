"""Public gathered vocab-shard permute, crop, and FP32 cast operator."""

import torch

from ..utils.registry import get_impl_by_name, register_impl, register_operator

_triton_fn = None
_torch_native_fn = None


def _check_inputs(gathered: torch.Tensor, output: torch.Tensor) -> None:
    if gathered.ndim != 3:
        raise ValueError(
            f"gathered must be 3D [world, num_tokens, shard_width], got shape {gathered.shape}"
        )
    if output.ndim != 2:
        raise ValueError(
            f"output must be 2D [num_rows, vocab_size], got shape {output.shape}"
        )
    if output.dtype != torch.float32:
        raise ValueError(f"output dtype must be torch.float32, got {output.dtype}")
    if output.stride(1) != 1:
        raise ValueError(
            f"output must be row-contiguous (stride(1) == 1), got stride {output.stride()}"
        )
    world, num_tokens, shard_width = gathered.shape
    num_rows, vocab_size = output.shape
    if num_rows > num_tokens:
        raise ValueError(
            f"output num_rows ({num_rows}) exceeds gathered num_tokens ({num_tokens})"
        )
    if vocab_size > world * shard_width:
        raise ValueError(
            f"output vocab_size ({vocab_size}) exceeds world * shard_width ({world * shard_width})"
        )


@register_impl("activation.gathered_shards_to_fp32", "auto")
@register_impl("activation.gathered_shards_to_fp32", "triton")
def _triton_impl(gathered: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.activation.gathered_shards_to_fp32 import (
            gathered_shards_to_fp32,
        )

        _triton_fn = gathered_shards_to_fp32
    return _triton_fn(gathered, output)


@register_impl("activation.gathered_shards_to_fp32", "torch_native")
def _torch_native_impl(gathered: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.activation.gathered_shards_to_fp32 import (
            gathered_shards_to_fp32,
        )

        _torch_native_fn = gathered_shards_to_fp32
    return _torch_native_fn(gathered, output)


@register_operator("activation.gathered_shards_to_fp32")
def gathered_shards_to_fp32(
    gathered: torch.Tensor,
    output: torch.Tensor,
    *,
    impl: str = "auto",
) -> torch.Tensor:
    """Permute, crop, and cast rank-major gathered logits to FP32 in-place into ``output``.

    ``auto`` selects the persistent contiguous Triton implementation without
    automatic fallback.

    Args:
        gathered: 3D rank-major tensor ``[world, num_tokens, shard_width]`` on NPU
            (typically BF16 or FP16).
        output: Pre-allocated 2D row-contiguous FP32 tensor ``[num_rows, vocab_size]``
            on the same NPU, with ``num_rows <= num_tokens`` and
            ``vocab_size <= world * shard_width``.
        impl: Keyword-only implementation name: ``auto``, ``triton``, or ``torch_native``.

    Returns:
        ``output`` populated with the permuted, cropped FP32 logits.
    """
    _check_inputs(gathered, output)
    impl_fn = get_impl_by_name("activation.gathered_shards_to_fp32", impl)
    return impl_fn(gathered, output)
