"""Public attention operators with explicit implementation selection."""

from .ada_block_sparse_attention import ada_block_sparse_attention
from .attention_sinks import attention_sinks
from .attention_sinks_prefill import attention_sinks_prefill
from .attention_update import attention_update
from .build_ngram_attention_mask import build_ngram_attention_mask
from .build_qsa_fia_mask import QSAFIAMaskWorkspace, build_qsa_fia_mask
from .compressor import compressor
from .compressor_v2 import compressor_v2
from .copy_qsa_fia_output import copy_qsa_fia_output
from .fia_prep import fia_prep
from .flash_attn import flash_attn
from .flash_attn_metadata import flash_attn_metadata
from .flash_decode_bnsd_with_gqa_share_sparse import (
    flash_decode_bnsd_with_gqa_share_sparse,
)
from .flash_mla import flash_mla, flash_mla_metadata
from .flash_prefill_bnsd_blockq_sparse_fia import flash_prefill_bnsd_blockq_sparse_fia
from .fused_infer_attention_score import (
    fused_infer_attention_score,
    fused_infer_attention_score_get_max_workspace,
    fused_infer_attention_score_out,
    fused_infer_attention_score_v2,
    fused_infer_attention_score_v2_get_max_workspace,
    fused_infer_attention_score_v2_out,
)
from .fused_quant_scatter_copy_sparse_flash_attention_v2 import (
    fused_quant_scatter_copy_sparse_flash_attention_v2,
)
from .fused_scatter_copy_sparse_flash_attention_split import (
    fused_scatter_copy_sparse_flash_attention_split,
)
from .generic_block_sparse_attention import (
    generic_block_sparse_attention,
    generic_block_sparse_attention_metadata,
)
from .gqa_share_sparse_decode import gqa_share_sparse_decode
from .kda import chunk_kda_fwd
from .kv_quant_sparse_attn_sharedkv import kv_quant_sparse_attn_sharedkv
from .kv_quant_sparse_attn_sharedkv_metadata import (
    kv_quant_sparse_attn_sharedkv_metadata_host,
)
from .kv_quant_sparse_flash_attention import kv_quant_sparse_flash_attention
from .kv_quant_sparse_flash_attention_torch_npu import (
    kv_quant_sparse_flash_attention_torch_npu,
)
from .laser_attention import la
from .looplm_dual_bank_sparse_attention import (
    build_loop_window_indices,
    looplm_dual_bank_sparse_attention,
)
from .mixed_quant_sparse_flash_mla import mixed_quant_sparse_flash_mla
from .mixed_quant_sparse_flash_mla_dsl import mixed_quant_sparse_flash_mla_dsl
from .mixed_quant_sparse_flash_mla_metadata import (
    get_mixed_quant_sparse_flash_mla_metadata_size,
    mixed_quant_sparse_flash_mla_metadata,
)
from .mixed_quant_sparse_flash_mla_metadata_dsl import (
    mixed_quant_sparse_flash_mla_metadata_dsl,
)
from .mla_preprocess import mla_preprocess
from .mla_prolog_v3 import mla_prolog_v3
from .mlaprolog_v4 import mlaprolog_v4
from .paged_attention import flash_attention_qlens, paged_attention, paged_attention_mla
from .paged_attention_sink_decode import paged_attention_sink_decode
from .paged_attention_sink_prefill import paged_attention_sink_prefill
from .paged_mtp_attention import paged_mtp_attention_decode
from .prepare_copy_sfa_metadata import prepare_copy_sfa_metadata
from .prepare_hif8_qsmla import prepare_hif8_qsmla
from .qsa_prefill import qsa_prefill
from .qsa_sort_count_groups import qsa_sort_count_groups
from .qsa_sparse_attention import qsa_sparse_attention
from .quant_flash_attn import quant_flash_attn
from .quant_flash_attn_metadata import quant_flash_attn_metadata
from .quant_sparse_flash_mla import quant_sparse_flash_mla
from .quant_sparse_flash_mla_metadata import (
    get_quant_sparse_flash_mla_metadata_size,
    quant_sparse_flash_mla_metadata,
)
from .rain_fusion_attention import rain_fusion_attention, rainfusionattention
from .sparse_attn_sharedkv import sparse_attn_sharedkv
from .sparse_block_estimate import sparse_block_estimate
from .sparse_flash_attention import sparse_flash_attention
from .sparse_flash_mla import sparse_flash_mla
from .sparse_flash_mla_metadata import (
    get_sparse_flash_mla_metadata_size,
    sparse_flash_mla_metadata,
)
from .unlimited_ocr_dash import (
    dash_prefill_score_geometry,
    dash_prefill_scores,
    dash_route_entmax,
    dash_sparse_attn_decode,
    dash_sparse_attn_prefill,
)

__all__ = [
    "QSAFIAMaskWorkspace",
    "ada_block_sparse_attention",
    "attention_sinks",
    "attention_sinks_prefill",
    "attention_update",
    "build_ngram_attention_mask",
    "build_qsa_fia_mask",
    "chunk_kda_fwd",
    "compressor",
    "compressor_v2",
    "copy_qsa_fia_output",
    "fia_prep",
    "flash_attn",
    "flash_attn_metadata",
    "flash_attention_qlens",
    "flash_decode_bnsd_with_gqa_share_sparse",
    "flash_mla",
    "flash_mla_metadata",
    "flash_prefill_bnsd_blockq_sparse_fia",
    "fused_scatter_copy_sparse_flash_attention_split",
    "fused_infer_attention_score",
    "fused_infer_attention_score_get_max_workspace",
    "fused_infer_attention_score_out",
    "fused_infer_attention_score_v2",
    "fused_infer_attention_score_v2_get_max_workspace",
    "fused_infer_attention_score_v2_out",
    "fused_quant_scatter_copy_sparse_flash_attention_v2",
    "generic_block_sparse_attention",
    "generic_block_sparse_attention_metadata",
    "get_mixed_quant_sparse_flash_mla_metadata_size",
    "get_quant_sparse_flash_mla_metadata_size",
    "get_sparse_flash_mla_metadata_size",
    "gqa_share_sparse_decode",
    "kv_quant_sparse_attn_sharedkv",
    "kv_quant_sparse_attn_sharedkv_metadata_host",
    "kv_quant_sparse_flash_attention",
    "kv_quant_sparse_flash_attention_torch_npu",
    "build_loop_window_indices",
    "la",
    "looplm_dual_bank_sparse_attention",
    "mixed_quant_sparse_flash_mla",
    "mixed_quant_sparse_flash_mla_dsl",
    "mixed_quant_sparse_flash_mla_metadata",
    "mixed_quant_sparse_flash_mla_metadata_dsl",
    "mla_preprocess",
    "mla_prolog_v3",
    "mlaprolog_v4",
    "paged_attention",
    "paged_attention_mla",
    "paged_attention_sink_decode",
    "paged_attention_sink_prefill",
    "paged_mtp_attention_decode",
    "prepare_copy_sfa_metadata",
    "prepare_hif8_qsmla",
    "qsa_prefill",
    "qsa_sort_count_groups",
    "qsa_sparse_attention",
    "quant_flash_attn",
    "quant_flash_attn_metadata",
    "rain_fusion_attention",
    "rainfusionattention",
    "sparse_attn_sharedkv",
    "sparse_block_estimate",
    "sparse_flash_attention",
    "quant_sparse_flash_mla",
    "quant_sparse_flash_mla_metadata",
    "sparse_flash_mla",
    "sparse_flash_mla_metadata",
    "dash_prefill_score_geometry",
    "dash_prefill_scores",
    "dash_route_entmax",
    "dash_sparse_attn_decode",
    "dash_sparse_attn_prefill",
]
