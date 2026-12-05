# Fused dual-bank sparse attention (LoopLM) for Ascend 950 (arch 3510): one
# bisheng-compiled CCE kernel archived into libsgl_cce_operators.a. The host
# launch guard lives in op_host/, the Torch binding in torch_adapter.cpp.
# Single variant: BM=64/BN=128, D=512, Dr=64, top-2048 + 128-window tile
# stream (GLM-5.4 surrogate dims; see the operator design freeze doc).
sgl_register_operator(
    ID cce_looplm_dual_bank_sparse_attention
    EXECUTION_UNIT CCE
    SUPPORTED_ARCHS 3510
    CPP_SOURCES op_host/looplm_dispatch.cpp
    TORCH_ADAPTER torch_adapter.cpp
)
sgl_register_cce_kernel(
    ID cce_looplm_dual_bank_sparse_attention
    ARCH 3510
    VARIANT h64
    SOURCE op_kernel/looplm_dual_bank_sfa.cce
    COMPILE_DEFINITIONS
        CCE_D_LATENT=512
        CCE_D_ROPE=64
        CCE_TOPK=2048
        CCE_WINDOW=128
        CCE_BM=64
        CCE_BN=128
)
# Same source, second bisheng build: fp8_e4m3 KV. The kernel symbols are
# macro-renamed so both objects coexist in libsgl_cce_operators.a; the host
# guard picks one per launch from the runtime KV dtype. The bf16 variant above
# is untouched (no CCE_KV_FP8), so its code and behaviour stay bit-identical.
sgl_register_cce_kernel(
    ID cce_looplm_dual_bank_sparse_attention
    ARCH 3510
    VARIANT h64_fp8
    SOURCE op_kernel/looplm_dual_bank_sfa.cce
    COMPILE_DEFINITIONS
        CCE_D_LATENT=512
        CCE_D_ROPE=64
        CCE_TOPK=2048
        CCE_WINDOW=128
        CCE_BM=64
        CCE_BN=128
        CCE_KV_FP8=1
        looplm_sfa=looplm_sfa_fp8
        cce_looplm_sfa_launch=cce_looplm_sfa_launch_fp8
        looplm_sfa_merge=looplm_sfa_merge_fp8
        cce_looplm_sfa_merge_launch=cce_looplm_sfa_merge_launch_fp8
)
