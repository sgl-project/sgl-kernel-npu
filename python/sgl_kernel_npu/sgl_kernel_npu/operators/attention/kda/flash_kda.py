"""FlashKDA prefill and scheduling for Ascend 950."""

from functools import lru_cache
from importlib import import_module

import torch

from ...utils.generation import Generation
from ...utils.registry import get_impl_by_name, register_impl, register_operator


@lru_cache(maxsize=1)
def _load_forward():
    return import_module(
        "sgl_kernel_npu.implementation.cannbot-dsl.attention.flash_kda"
    ).flash_kda_inference


@lru_cache(maxsize=1)
def _load_metadata():
    from ...._third_party.sgl_ops_transformer.ops import flash_kda_metadata

    return flash_kda_metadata


@register_impl(
    "attention.kda.flash_kda",
    "auto",
    supported_generations={Generation.ARCH35},
)
@register_impl(
    "attention.kda.flash_kda",
    "cannbot_dsl",
    supported_generations={Generation.ARCH35},
)
def _forward(q, *args, **kwargs):
    with torch.npu.device(q.device), torch.inference_mode():
        return _load_forward()(q, *args, **kwargs)


@register_impl(
    "attention.kda.flash_kda_metadata",
    "auto",
    supported_generations={Generation.ARCH35},
)
@register_impl(
    "attention.kda.flash_kda_metadata",
    "cannbot_dsl",
    supported_generations={Generation.ARCH35},
)
def _metadata(cu_seqlens=None, seqused=None, **kwargs):
    ref = cu_seqlens if cu_seqlens is not None else seqused
    device = ref.device if ref is not None else torch.npu.current_device()
    # Keep the schedule versioned even when the caller runs under inference_mode.
    with torch.npu.device(device), torch.inference_mode(False):
        return _load_metadata()(cu_seqlens, seqused, **kwargs)


@register_operator("attention.kda.flash_kda_metadata")
def flash_kda_metadata(
    cu_seqlens=None,
    seqused=None,
    *,
    batch_size,
    nheads_qk,
    nheads_v,
    seqlens,
    headdim_qk=128,
    headdim_v=128,
    layout="TND",
    impl="auto",
):
    """Build an INT32 forward schedule for matching layers on one NPU.

    For TND, pass contiguous INT32 cumulative offsets and total tokens as
    seqlens. Keep the original versioned length tensors and metadata unchanged
    to reuse the validated schedule across layers.
    """
    return get_impl_by_name("attention.kda.flash_kda_metadata", impl)(
        cu_seqlens,
        seqused,
        batch_size=batch_size,
        nheads_qk=nheads_qk,
        nheads_v=nheads_v,
        seqlens=seqlens,
        headdim_qk=headdim_qk,
        headdim_v=headdim_v,
        layout=layout,
    )


@register_operator("attention.kda.flash_kda")
def flash_kda(
    q,
    k,
    v,
    g,
    beta,
    metadata,
    initial_state=None,
    A_log=None,
    dt_bias=None,
    cu_seqlens=None,
    cu_seqlens_cpu=None,
    seqused=None,
    *,
    scale=128**-0.5,
    output_final_state=False,
    return_intermediate_states=False,
    use_qk_l2norm_in_kernel=True,
    use_gate_in_kernel=True,
    use_beta_sigmoid_in_kernel=True,
    allow_neg_eigval=False,
    disable_recompute=False,
    lower_bound=None,
    layout="TND",
    impl="auto",
):
    """Run inference-only FlashKDA with BF16 Q/K/V and head dimension 128.

    Pass the schedule returned by flash_kda_metadata. Returns the attention
    output, optional FP32 final state and optional BF16 chunk entry states.
    TND chunk states use the native padded FlashKDA indexing scheme.
    """
    return get_impl_by_name("attention.kda.flash_kda", impl)(
        q,
        k,
        v,
        g,
        beta,
        metadata,
        initial_state=initial_state,
        A_log=A_log,
        dt_bias=dt_bias,
        cu_seqlens=cu_seqlens,
        cu_seqlens_cpu=cu_seqlens_cpu,
        seqused=seqused,
        scale=scale,
        output_final_state=output_final_state,
        return_intermediate_states=return_intermediate_states,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=use_gate_in_kernel,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        disable_recompute=disable_recompute,
        lower_bound=lower_bound,
        layout=layout,
    )
