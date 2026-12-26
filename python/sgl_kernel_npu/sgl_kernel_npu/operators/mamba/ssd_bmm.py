"""Public SSD preprocessing operator."""

import torch

from ..utils.registry import get_impl_by_name, register_impl, register_operator

_bmm_chunk_triton_fn = None
_bmm_chunk_torch_native_fn = None


@register_impl("mamba.ssd_bmm_chunk_fwd", "auto")
@register_impl("mamba.ssd_bmm_chunk_fwd", "triton")
def _bmm_chunk_triton(a, b, chunk_size, seq_idx, causal, output_dtype):
    global _bmm_chunk_triton_fn
    if _bmm_chunk_triton_fn is None:
        from ...implementation.triton.mamba.ssd_bmm import _bmm_chunk_fwd

        _bmm_chunk_triton_fn = _bmm_chunk_fwd
    return _bmm_chunk_triton_fn(
        a, b, chunk_size, seq_idx=seq_idx, causal=causal, output_dtype=output_dtype
    )


@register_impl("mamba.ssd_bmm_chunk_fwd", "torch_native")
def _bmm_chunk_torch_native(a, b, chunk_size, seq_idx, causal, output_dtype):
    global _bmm_chunk_torch_native_fn
    if _bmm_chunk_torch_native_fn is None:
        from ...implementation.torch_native.mamba.ssd_bmm import chunk_bmm

        _bmm_chunk_torch_native_fn = chunk_bmm
    return _bmm_chunk_torch_native_fn(a, b, chunk_size, seq_idx, output_dtype)


@register_operator("mamba.ssd_bmm_chunk_fwd")
def ssd_bmm_chunk_fwd(
    a, b, chunk_size, seq_idx=None, causal=False, output_dtype=None, *, impl="auto"
):
    """Compute chunk-local products of [B, L, F] or [B, L, G, F] inputs.

    Mismatched request IDs are masked. With causal=True, tiles strictly above
    the diagonal may be skipped.

    Args:
        a (torch.Tensor): Floating-point tensor of shape [B, L, F] or [B, L, G, F].
        b (torch.Tensor): Floating-point tensor with the same shape as ``a``.
        chunk_size (int): Positive physical chunk length K.
        seq_idx (torch.Tensor, optional): Integer request IDs of shape [B, L]
            on the same device as ``a``. Default: None.
        causal (bool): Fifth positional argument; if True, tiles wholly above
            the diagonal may be skipped. Default: False.
        output_dtype (torch.dtype, optional): Sixth positional argument; dtype
            of the output tensor. Defaults to ``a.dtype``.
        impl (str): Backend implementation: "auto", "triton", or "torch_native".
            "auto" selects Triton. Default: "auto".

    Returns:
        torch.Tensor: Chunk-local products of shape [B, C, K, K] or
            [B, C, G, K, K], where C = ceil(L / K).
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if a.ndim not in (3, 4) or a.shape != b.shape:
        raise ValueError("a and b must have matching 3-D or 4-D shapes")

    if seq_idx is not None:
        if seq_idx.shape != a.shape[:2]:
            raise ValueError(
                "seq_idx must match the batch and sequence dimensions of a"
            )
        try:
            torch.iinfo(seq_idx.dtype)
        except TypeError as exc:
            raise ValueError("seq_idx must have an integer dtype") from exc
        if seq_idx.is_quantized:
            raise ValueError("seq_idx must have an integer dtype")
        if seq_idx.device != a.device:
            raise ValueError("seq_idx must be on the same device as a")

    return get_impl_by_name("mamba.ssd_bmm_chunk_fwd", impl)(
        a, b, chunk_size, seq_idx, causal, output_dtype
    )
