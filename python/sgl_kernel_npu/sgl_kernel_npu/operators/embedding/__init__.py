"""Embedding metadata operators with implementation selection."""

from .compute_n_gram_ids import compute_n_gram_ids
from .engram_mapped_gather import mapped_engram_gather
from .engram_offload_dequant import engram_offload_dequant
from .engram_offload_encode import engram_offload_encode
from .update_oe_token_table import update_oe_token_table

__all__ = [
    "engram_offload_dequant",
    "engram_offload_encode",
    "compute_n_gram_ids",
    "mapped_engram_gather",
    "update_oe_token_table",
]
