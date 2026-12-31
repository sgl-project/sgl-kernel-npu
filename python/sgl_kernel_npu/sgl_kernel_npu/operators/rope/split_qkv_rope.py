# SPDX-License-Identifier: Apache-2.0

import torch

from ..utils.buffers import check_disjoint, check_input, check_row_width, check_tensor
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_triton_fn = None
_torch_native_fn = None


@register_impl("rope.split_qkv_rope", "auto")
@register_impl("rope.split_qkv_rope", "triton")
def _triton_impl(projection, cos, sin, *, out, head_first=False):
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.rope.split_qkv_rope import split_qkv_rope

        _triton_fn = split_qkv_rope
    return _triton_fn(projection, cos, sin, out=out, head_first=head_first)


@register_impl("rope.split_qkv_rope", "torch_native")
def _torch_native_impl(projection, cos, sin, *, out, head_first=False):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.rope.split_qkv_rope import split_qkv_rope

        _torch_native_fn = split_qkv_rope
    return _torch_native_fn(projection, cos, sin, out=out, head_first=head_first)


@register_operator("rope.split_qkv_rope")
def split_qkv_rope(
    projection: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    out: tuple[torch.Tensor, ...],
    head_first: bool = False,
    impl: str = "auto",
) -> tuple[torch.Tensor, ...]:
    """Split BF16 [T,P*H*D] projections into P contiguous [T,H,D] buffers.

    With head_first=True, each destination is contiguous [H,T,D].
    P is 2 for KV and 3 for QKV. Rotate Q/K with the first D/2 columns
    of matching FP32 [T,D/2] or [T,D] tables. Copy V unchanged. The
    outputs must be disjoint from each other and all inputs, including
    projection. Return out in projection order. auto uses Triton.
    """
    check_input(projection)
    if len(out) not in (2, 3) or out[0].ndim != 3:
        raise ValueError("out must contain two or three rank-3 tensors")
    if head_first:
        heads, tokens, dim = out[0].shape
    else:
        tokens, heads, dim = out[0].shape
    if projection.shape != (tokens, len(out) * heads * dim) or dim < 4:
        raise ValueError(
            "projection must match the output heads and head dimension >= 4"
        )
    check_row_width(heads * dim)
    if cos.shape not in ((tokens, dim // 2), (tokens, dim)):
        raise ValueError("cos must contain half or all of each head per token")
    for name, table in (("cos", cos), ("sin", sin)):
        check_tensor(name, table, cos.shape, torch.float32, projection.device)
    for dest in out:
        check_tensor("out", dest, out[0].shape, torch.bfloat16, projection.device)
    check_disjoint(out, projection, cos, sin)
    return get_impl_by_name("rope.split_qkv_rope", impl)(
        projection, cos, sin, out=out, head_first=head_first
    )
