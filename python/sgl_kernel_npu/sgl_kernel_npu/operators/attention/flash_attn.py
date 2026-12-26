"""CANN non-quantized FlashAttention and an independent PyTorch reference."""

from typing import Optional, Tuple

import torch

from ..utils.cann import detect_cann_version
from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_cann_fn = None
_torch_native_fn = None


@register_impl(
    "attention.flash_attn", "auto", supported_generations={Generation.ARCH35}
)
@register_impl(
    "attention.flash_attn",
    "cann_ops_transformer",
    supported_generations={Generation.ARCH35},
)
def _cann_impl(*args, **kwargs):
    global _cann_fn
    # TODO: Add support for CANN 9.3 in a follow-up.
    version = detect_cann_version()
    if not version.startswith("9.2."):
        raise RuntimeError(f"flash_attn requires CANN 9.2.x, detected CANN {version}")
    if _cann_fn is None:
        from cann_ops_transformer.ops import flash_attn

        _cann_fn = flash_attn
    return _cann_fn(*args, **kwargs)


@register_impl(
    "attention.flash_attn", "torch_native", supported_generations={Generation.ARCH35}
)
def _torch_native_impl(*args, **kwargs):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.attention.flash_attn import flash_attn

        _torch_native_fn = flash_attn
    return _torch_native_fn(*args, **kwargs)


@register_operator("attention.flash_attn")
def flash_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    block_table: Optional[torch.Tensor] = None,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_kv: Optional[torch.Tensor] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_kv: Optional[torch.Tensor] = None,
    sinks: Optional[torch.Tensor] = None,
    attn_mask: Optional[torch.Tensor] = None,
    metadata: Optional[torch.Tensor] = None,
    softmax_scale: float = 1.0,
    mask_mode: int = 0,
    win_left: int = -1,
    win_right: int = -1,
    max_seqlen_q: int = -1,
    max_seqlen_kv: int = -1,
    layout_q: str = "BSND",
    layout_kv: str = "BSND",
    layout_out: str = "BSND",
    return_softmax_lse: bool = False,
    impl: str = "auto",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute FP16/BF16 grouped-query attention on Ascend 950.

    q, k, and v use the specified CANN layouts. Paged KV layouts require
    block_table and per-request length information. Pass metadata built by
    flash_attn_metadata using the same head counts, lengths, layouts and mask
    settings. auto and cann_ops_transformer require CANN 9.2.x.

    torch_native computes a CPU FP32 reference for TND queries and output,
    PA_BBND or PA_BNBD KV and mask modes 0/3. It does not need metadata.
    Returns the attention output and the FP32 softmax LSE tensor.
    With LSE disabled, torch_native and CANN 9.2 B069 return an empty FP32 tensor.
    """
    impl_fn = get_impl_by_name("attention.flash_attn", impl)
    return impl_fn(
        q,
        k,
        v,
        block_table=block_table,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_kv=cu_seqlens_kv,
        seqused_q=seqused_q,
        seqused_kv=seqused_kv,
        sinks=sinks,
        attn_mask=attn_mask,
        metadata=metadata,
        softmax_scale=softmax_scale,
        mask_mode=mask_mode,
        win_left=win_left,
        win_right=win_right,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_kv=max_seqlen_kv,
        layout_q=layout_q,
        layout_kv=layout_kv,
        layout_out=layout_out,
        return_softmax_lse=return_softmax_lse,
    )
