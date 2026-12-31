"""DSV4.1 MLA projection and in-place sliding-window cache update on Arch22."""

import torch

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_OP_NAME = "attention.dsv41_mla_prolog"


def _fake_prolog(
    x,
    wqa,
    wqb,
    wkv,
    q_norm_weight,
    kv_norm_weight,
    cos,
    sin,
    slots,
    swa_cache,
    eps,
    wqb_scale=None,
    return_kv=True,
    nz=False,
    dynamic_tiling=True,
    nz_first=False,
):
    rows = x.shape[0]
    return (
        x.new_empty(rows, wqb.shape[1] // 512, 512),
        x.new_empty(rows, 1280),
        x.new_empty(rows if return_kv else 0, 512),
    )


# A selective wheel or another architecture may omit this native kernel.
if hasattr(torch.ops.npu, "mla_preprocess_dsv41"):
    torch.library.register_fake("npu::mla_preprocess_dsv41")(_fake_prolog)


def load_dsv41_mla_prolog():
    if not hasattr(torch.ops.npu, "mla_preprocess_dsv41"):
        raise RuntimeError(
            "Build sgl-kernel-npu for arch 2201 with --ops mla_preprocess_dsv41"
        )
    return torch.ops.npu.mla_preprocess_dsv41.default


@register_impl(_OP_NAME, "auto", supported_generations={Generation.ARCH22})
@register_impl(_OP_NAME, "ascendc", supported_generations={Generation.ARCH22})
def _ascendc_impl(
    x,
    wqa,
    wqb,
    wkv,
    q_norm_weight,
    kv_norm_weight,
    cos,
    sin,
    slots,
    swa_cache,
    eps,
    wqb_scale=None,
    return_kv=True,
    dynamic_tiling=True,
):
    op = load_dsv41_mla_prolog()
    get_format = torch.ops.npu.get_npu_format
    first_format = get_format(wqa)
    if (
        first_format not in (2, 29)
        or (wkv is None and first_format == 29)
        or (wkv is not None and get_format(wkv) != first_format)
    ):
        raise ValueError("Expected ND WQA/WKV or separate matching NZ weights")
    qb_format = get_format(wqb)
    if qb_format not in (2, 29) or (qb_format == 29 and wqb_scale is None):
        raise ValueError("Expected ND WQB or quantized NZ WQB")
    return op(
        x,
        wqa,
        wqb,
        wkv,
        q_norm_weight,
        kv_norm_weight,
        cos,
        sin,
        slots.to(dtype=torch.int64).contiguous(),
        swa_cache,
        eps,
        wqb_scale,
        return_kv,
        qb_format == 29,
        dynamic_tiling,
        first_format == 29,
    )


@register_impl(_OP_NAME, "torch_native", supported_generations={Generation.ARCH22})
def _torch_native_impl(*args, **kwargs):
    from ...implementation.torch_native.attention.dsv41_mla_prolog import (
        dsv41_mla_prolog,
    )

    return dsv41_mla_prolog(*args, **kwargs)


@register_operator(_OP_NAME)
def dsv41_mla_prolog(
    x,
    wqa,
    wqb,
    wkv,
    q_norm_weight,
    kv_norm_weight,
    cos,
    sin,
    slots,
    swa_cache,
    eps,
    wqb_scale=None,
    return_kv=True,
    dynamic_tiling=True,
    *,
    impl="auto",
):
    """Weights are [in, out]. WQA includes WKV when wkv is None.

    Separate BF16 WQA/WKV may share the NZ layout. INT8 WQB uses its own
    format. Mutates BF16 PA_ND SWA and returns Q, latent and optional current KV.
    """
    return get_impl_by_name(_OP_NAME, impl)(
        x,
        wqa,
        wqb,
        wkv,
        q_norm_weight,
        kv_norm_weight,
        cos,
        sin,
        slots,
        swa_cache,
        eps,
        wqb_scale,
        return_kv,
        dynamic_tiling,
    )
