# Direct-launch CCE operators for DFlash2 speculative decoding on Ascend 950 (arch 3510)
# and Ascend 910C/910B (arch 2201):
#   - cce_vocab_topk: single-pass HBM-saturated large-vocab (248K) Top-K (K <= 64)
#   - cce_dflash_selector_walk: fused CandidateSelector.sample_path lattice walk
#   - cce_cache_loc_update / cce_cache_loc_assign: packed KV cache-slot gather/scatter
sgl_register_operator(
    ID cce_dflash_ops
    EXECUTION_UNIT CCE
    SUPPORTED_ARCHS 2201 3510
    TORCH_ADAPTER torch_adapter.cpp
)
sgl_register_cce_kernel(
    ID cce_dflash_ops
    ARCH 3510
    VARIANT default
    SOURCE op_kernel/dflash_ops.cce
)
sgl_register_cce_kernel(
    ID cce_dflash_ops
    ARCH 2201
    VARIANT default
    SOURCE op_kernel/dflash_ops_arch22.cce
)
