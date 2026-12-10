"""Public move_mla_kv_cache operator and implementation registration."""

import torch

from ..utils.registry import get_impl_by_name, register_impl, register_operator
from .mem_cache_utils import check_cache_move_layout

_triton_fn = None
_torch_native_fn = None


@register_impl("mem_cache.move_mla_kv_cache", "auto")
@register_impl("mem_cache.move_mla_kv_cache", "triton")
def _triton_impl(*args, **kwargs):
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.mem_cache.move_mla_kv_cache import (
            move_mla_kv_cache,
        )

        _triton_fn = move_mla_kv_cache
    return _triton_fn(*args, **kwargs)


@register_impl("mem_cache.move_mla_kv_cache", "torch_native")
def _torch_native_impl(*args, **kwargs):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.mem_cache.move_mla_kv_cache import (
            move_mla_kv_cache,
        )

        _torch_native_fn = move_mla_kv_cache
    return _torch_native_fn(*args, **kwargs)


@register_operator("mem_cache.move_mla_kv_cache")
def move_mla_kv_cache(
    k_cache: torch.Tensor,
    rope_cache: torch.Tensor,
    tgt_loc: torch.Tensor,
    src_loc: torch.Tensor,
    page_size: int,
    use_fia_nz: bool = False,
    *,
    impl: str = "auto",
) -> None:
    """Move MLA latent and RoPE rows in place from a source snapshot.

    ``k_cache`` and ``rope_cache`` are FP16/BF16 [layers, pages, slots, 1, dim]
    tensors with matching layer, page, and slot sizes.
    ``tgt_loc`` and ``src_loc`` are matching int32/int64 slot lists, with unique
    non-identity targets and optional repeated self-copy padding. ``page_size``
    matches the positive slot size of both tensors. With ``use_fia_nz`` the
    buffers have packed contiguous [layers, pages, dim/16, slots, 16] storage
    and widths divisible by 16. The reserved padding slot cannot be a real
    destination. ND uses contiguous rows with a fixed slot stride across pages.
    ``impl`` selects a backend; ``auto`` selects Triton.
    """
    check_cache_move_layout(k_cache, rope_cache, use_fia_nz=use_fia_nz)
    if page_size <= 0 or page_size != k_cache.shape[2]:
        raise ValueError(
            "page_size must match the positive slot dimension of both caches."
        )
    if k_cache.shape[3] != 1 or rope_cache.shape[3] != 1:
        raise ValueError("MLA caches require one head per slot.")
    return get_impl_by_name("mem_cache.move_mla_kv_cache", impl)(
        k_cache, rope_cache, tgt_loc, src_loc, page_size, use_fia_nz
    )
