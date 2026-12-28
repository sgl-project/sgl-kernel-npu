"""CANN 9.1 exposes shared-KV attention only on arch35."""

from ..._third_party import sgl_cann_recipes_infer as recipes

npu_quant_lightning_indexer = recipes.npu_quant_lightning_indexer
npu_quant_lightning_indexer_metadata = recipes.npu_quant_lightning_indexer_metadata


def npu_kv_quant_sparse_attn_sharedkv(*args, **kwargs):
    return recipes.npu_kv_quant_sparse_attn_sharedkv(*args, **kwargs)


def npu_kv_quant_sparse_attn_sharedkv_metadata(**kwargs):
    return recipes.npu_kv_quant_sparse_attn_sharedkv_metadata(**kwargs)
