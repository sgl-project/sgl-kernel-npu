"""Single-launch KDA decode and dense speculative verification on Ascend 950."""

import torch

from ...utils.generation import Generation
from ...utils.registry import get_impl_by_name, register_impl, register_operator

_NAME = "attention.kda.fused_kda"


@register_impl(_NAME, "auto", supported_generations=[Generation.ARCH35])
@register_impl(_NAME, "cce", supported_generations=[Generation.ARCH35])
def _cce(*args):
    return torch.ops.cce.fused_kda(*args)


@register_operator(_NAME)
def fused_kda(
    qkv,
    a,
    beta,
    z,
    conv_weight,
    A_log,
    dt_bias,
    norm_weight,
    conv_state,
    state,
    indices,
    *,
    steps=1,
    accepted=None,
    snapshots=None,
    dest=None,
    scale=128**-0.5,
    lower_bound=None,
    l2_eps=1e-12,
    rms_eps=1e-5,
    residual=None,
    dither=False,
    narrow=None,
    impl="auto",
):
    """Fuse width-4 causal convolution, SiLU, KDA and sigmoid-gated RMSNorm.

    BF16 row-packed projections are [B*S,3*H*128], [B*S,H*128], [B*S,H]
    and [B*S,H*128]. Use BF16 conv_weight [4,3*H*128] and norm_weight
    [128], FP32 A_log [H] and dt_bias [H*128]. State [slots,H,V,K] may
    be a transposed KV view, with K=V=128. BF16 and FP32 storage both
    accumulate in FP32. Return BF16 [B*S,H,128].

    The experimental KDA_RESIDUAL build also accepts a zero-initialized
    uint8 [slots,H,4096 or 8192] correction pool for KV decode only.
    Keep it paired with the main state for every update, copy and reset.
    KDA_PACKED_R4 also accepts narrow, a contiguous int32 [slots] tensor.
    One selects narrow thresholds, zero selects full width. Keep it alive
    for graph replay and refresh it whenever a cache slot is reassigned.
    Alternatively, dither=True adjusts BF16 rounding deterministically
    with no side buffer. The optional FP16 KV cache has a narrower range
    than BF16. These three experimental decode options are exclusive.

    Decode updates selected state and BF16 conv_state [slots,3,3*H*128].
    For dense verify, supply accepted and dest (int32 [B]) plus separate
    snapshots [scratch,S,H,V,K] in state dtype. VK-contiguous snapshots
    work with either state layout. With a KV state, snapshots may also be a
    transpose(-1,-2) view of contiguous [scratch,S,H,K,V] storage to avoid
    converting the checkpoint. History has S+2 rows and
    shifts from max(accepted-1,0). Verify updates history and snapshots
    but never overwrites checkpoint state. Use unique valid indices and
    destinations. Negative indices are padding, negative dest skips stores.
    Set lower_bound to a negative number for bounded sigmoid decay, or
    leave it unset for softplus. Set l2_eps=1e-6 for the Kimi K3 convention.
    """
    if lower_bound is not None and lower_bound >= 0:
        raise ValueError("lower_bound must be negative or None")
    return get_impl_by_name(_NAME, impl)(
        qkv, a, beta, z, conv_weight, A_log, dt_bias, norm_weight,
        conv_state, state, indices, accepted, snapshots, dest, steps,
        scale, 0.0 if lower_bound is None else lower_bound, l2_eps, rms_eps,
        *((residual, dither) if residual is not None or dither or narrow is not None else ()),
        *((narrow,) if narrow is not None else ()),
    )


def commit_kda(conv_state, state, snapshots, indices, source, last_steps):
    """Commit accepted dense KDA steps and roll back the convolution window.

    Pass all layers together. History [L,pool,S+2,3*H*128], state
    [L,pool,H,V,K] and snapshots [L,scratch,S,H,V,K] use the same
    convention as fused_kda. State and snapshots must have matching
    physical KV or VK layout. All three metadata tensors are int32 [B].
    indices identifies unique writable slots, source identifies scratch
    slots, and last_steps is the zero-based last accepted token. Invalid
    metadata skips the request. This operation does not copy tracking slots.
    """
    torch.ops.cce.kda_commit(conv_state, state, snapshots, indices, source, last_steps)
