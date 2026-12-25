"""TorchNPU quantized KV sparse flash attention adapter."""

import torch
import torch_npu

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_OP_NAME = "attention.kv_quant_sparse_flash_attention_torch_npu"
_native_impl = None


@register_impl(_OP_NAME, "auto", excluded_generations={Generation.ARCH35})
@register_impl(_OP_NAME, "ops-transformer")
def _torch_npu_impl(
    query,
    key,
    value,
    sparse_indices,
    scale_value,
    key_quant_mode,
    value_quant_mode,
    **kwargs,
):
    return torch_npu.npu_kv_quant_sparse_flash_attention(
        query,
        key,
        value,
        sparse_indices,
        scale_value,
        key_quant_mode,
        value_quant_mode,
        **kwargs,
    )


@register_impl(_OP_NAME, "auto", supported_generations={Generation.ARCH35})
def _auto_impl(*args, **kwargs):
    if _supports_packed(*args, **kwargs):
        return _run_packed(*args, **kwargs)
    return _torch_npu_impl(*args, **kwargs)


@register_impl(_OP_NAME, "ascendc", supported_generations={Generation.ARCH35})
def _packed_impl(*args, **kwargs):
    if not _supports_packed(*args, **kwargs):
        raise NotImplementedError(
            "ascendc requires shared FP8 TND/PA_BSND MLA with RoPE64"
        )
    return _run_packed(*args, **kwargs)


def _supports_packed(
    query,
    key,
    value,
    sparse_indices,
    scale_value,
    key_quant_mode,
    value_quant_mode,
    *,
    block_table=None,
    actual_seq_lengths_query=None,
    actual_seq_lengths_kv=None,
    layout_query=None,
    layout_kv=None,
    sparse_mode=None,
    attention_mode=None,
    quant_scale_repo_mode=None,
    tile_size=None,
    rope_head_dim=None,
    sparse_block_size=1,
    key_dequant_scale=None,
    value_dequant_scale=None,
    **extra,
):
    # The packed kernel reads V from K. Never discard a separate V or SDK options.
    return (
        not extra
        and key is value
        and key.dtype in (torch.float8_e4m3fn, torch.uint8)
        and query.dtype == torch.bfloat16
        and query.ndim == 3
        and query.size(-1) == 576
        and key.ndim == 4
        and key.shape[-2:] == (1, 656)
        and (key_quant_mode, value_quant_mode, quant_scale_repo_mode) == (2, 2, 1)
        and key_dequant_scale is None
        and value_dequant_scale is None
        and (layout_query, layout_kv) == ("TND", "PA_BSND")
        and (sparse_block_size, sparse_mode, attention_mode) == (1, 3, 2)
        and (tile_size, rope_head_dim) == (128, 64)
        and sparse_indices.dtype == torch.int32
        and isinstance(block_table, torch.Tensor)
        and block_table.dtype == torch.int32
        and isinstance(actual_seq_lengths_query, torch.Tensor)
        and actual_seq_lengths_query.dtype == torch.int32
        and isinstance(actual_seq_lengths_kv, torch.Tensor)
        and actual_seq_lengths_kv.dtype == torch.int32
    )


def _run_packed(query, key, value, sparse_indices, scale_value, *args, **kwargs):
    return torch.ops.npu.kv_quant_sparse_flash_attention_causal(
        query,
        None,
        key,
        sparse_indices,
        kwargs["block_table"],
        kwargs["actual_seq_lengths_query"],
        kwargs["actual_seq_lengths_kv"],
        scale_value,
    )


@register_impl(_OP_NAME, "torch_native")
def _torch_native_impl(*args, **kwargs):
    global _native_impl
    if _native_impl is None:
        from ...implementation.torch_native.attention.kv_quant_sparse_flash_attention_torch_npu import (
            kv_quant_sparse_flash_attention_torch_npu,
        )

        _native_impl = kv_quant_sparse_flash_attention_torch_npu
    return _native_impl(*args, **kwargs)


@register_operator(_OP_NAME)
def kv_quant_sparse_flash_attention_torch_npu(
    query,
    key,
    value,
    sparse_indices,
    scale_value,
    key_quant_mode,
    value_quant_mode,
    *,
    impl="auto",
    **kwargs,
):
    """Return TorchNPU quantized sparse attention for separate key/value inputs.

    query and sparse_indices describe the query rows and their selected KV
    positions. The quant modes describe the key/value encoding. Optional SDK
    keywords include dequant scales, page and length metadata, and layouts.
    On A5, auto selects ascendc for SGLang's shared FP8 TND/PA_BSND cache
    with BF16 queries, 128-wide tiles and RoPE64. Other calls use ops-transformer.
    """
    return get_impl_by_name(_OP_NAME, impl)(
        query,
        key,
        value,
        sparse_indices,
        scale_value,
        key_quant_mode,
        value_quant_mode,
        **kwargs,
    )
