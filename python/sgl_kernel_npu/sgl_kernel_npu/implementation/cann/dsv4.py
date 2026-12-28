"""First-level adapters for the bundled DSV4 attention, cache and index kernels."""

import torch

from ..._third_party.sgl_ops_transformer_dsv4 import ops

# Only the QLI pair is present on both architectures in both 9.2 and 9.3.
quant_lightning_indexer = ops.quant_lightning_indexer
quant_lightning_indexer_metadata = ops.quant_lightning_indexer_metadata


def mixed_quant_sparse_flash_mla_metadata(**kwargs):
    return ops.mixed_quant_sparse_flash_mla_metadata(**kwargs)


def _check_int8_cache(name, cache):
    if cache.dtype != torch.int8 or cache.ndim != 4 or cache.shape[-2:] != (1, 608):
        raise ValueError(f"{name} must be an int8 [pages, page_size, 1, 608] tensor")


def kv_compress_epilog(cache, x, slot_mapping, **kwargs):
    # CANN writes bytes in place. Both FP8 and signed INT8 retain their storage dtype.
    ops.kv_compress_epilog(cache.view(torch.uint8), x, slot_mapping, **kwargs)
    return cache


def int8_kv_compress_epilog(cache, x, slot_mapping, **kwargs):
    if kwargs["quant_mode"] != "int8_bf16" or kwargs["quant_group_size"] != 64:
        raise ValueError(
            "A3 INT8 KV requires quant_mode='int8_bf16' and quant_group_size=64"
        )
    _check_int8_cache("kv_compress_cache", cache)
    return kv_compress_epilog(cache, x, slot_mapping, **kwargs)


def int8_mixed_quant_sparse_flash_mla(q, **kwargs):
    for name in ("ori_kv", "cmp_kv"):
        if kwargs.get(name) is not None:
            _check_int8_cache(name, kwargs[name])
    return ops.mixed_quant_sparse_flash_mla(q, **kwargs)


def mixed_quant_sparse_flash_mla(q, **kwargs):
    out, lse = ops.mixed_quant_sparse_flash_mla(q, **kwargs)
    if not kwargs.get("return_softmax_lse", False):
        lse = torch.empty(0, dtype=torch.float32, device=q.device)
    return out, lse


def quant_sparse_lightning_indexer(
    q, k, weights, q_scale, k_scale, topk, quant_mode, **kwargs
):
    return ops.quant_sparse_lightning_indexer(
        q, k, weights, q_scale, k_scale, topk, quant_mode, **kwargs
    )


def quant_sparse_lightning_indexer_metadata(
    num_heads_q, num_heads_k, head_dim, topk, quant_mode, **kwargs
):
    return ops.quant_sparse_lightning_indexer_metadata(
        num_heads_q, num_heads_k, head_dim, topk, quant_mode, **kwargs
    )
