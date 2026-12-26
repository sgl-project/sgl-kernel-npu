"""CANN scheduling metadata for non-quantized FlashAttention."""

from typing import Optional

import torch

from ..utils.cann import detect_cann_version
from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_cann_fn = None


@register_impl(
    "attention.flash_attn_metadata", "auto", supported_generations={Generation.ARCH35}
)
@register_impl(
    "attention.flash_attn_metadata",
    "cann_ops_transformer",
    supported_generations={Generation.ARCH35},
)
def _cann_impl(*args, **kwargs):
    global _cann_fn
    # TODO: Add support for CANN 9.3 in a follow-up.
    version = detect_cann_version()
    if not version.startswith("9.2."):
        raise RuntimeError(
            f"flash_attn_metadata requires CANN 9.2.x, detected CANN {version}"
        )
    if _cann_fn is None:
        from cann_ops_transformer.ops import flash_attn_metadata

        _cann_fn = flash_attn_metadata
    return _cann_fn(*args, **kwargs)


@register_operator("attention.flash_attn_metadata")
def flash_attn_metadata(
    num_heads_q: int,
    num_heads_kv: int,
    head_dim: int,
    *,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_kv: Optional[torch.Tensor] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_kv: Optional[torch.Tensor] = None,
    batch_size: Optional[int] = -1,
    max_seqlen_q: int = -1,
    max_seqlen_kv: int = -1,
    mask_mode: int = 0,
    win_left: int = -1,
    win_right: int = -1,
    layout_q: str = "BSND",
    layout_kv: str = "BSND",
    layout_out: str = "BSND",
    impl: str = "auto",
) -> torch.Tensor:
    """Build the opaque device schedule consumed by flash_attn on Ascend 950.

    The lengths, layouts and masking attributes must match the subsequent
    attention call. The CANN implementation consumes the length tensors
    directly and determines the schedule shape. Both auto and the explicit
    cann_ops_transformer backend require CANN 9.2.x.
    """
    impl_fn = get_impl_by_name("attention.flash_attn_metadata", impl)
    return impl_fn(
        num_heads_q,
        num_heads_kv,
        head_dim,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_kv=cu_seqlens_kv,
        seqused_q=seqused_q,
        seqused_kv=seqused_kv,
        batch_size=batch_size,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_kv=max_seqlen_kv,
        mask_mode=mask_mode,
        win_left=win_left,
        win_right=win_right,
        layout_q=layout_q,
        layout_kv=layout_kv,
        layout_out=layout_out,
    )
