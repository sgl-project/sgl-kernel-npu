# Direct-launch CCE operators for Ascend 950 (arch 3510):
# - cce_hc_combine_and_norm: fused 4-stream HC gate dot + combine + next-layer Grouped Gemma RMSNorm
# - cce_hc_mix: fused 56-AIV split-K down+silu and up+sigmoid_mix for decode, plus prefill epilogues
# - cce_grouped_gemma_rmsnorm: single-pass register-SIMD Grouped Gemma RMSNorm
sgl_register_operator(
    ID cce_hyper_conn
    EXECUTION_UNIT CCE
    SUPPORTED_ARCHS 3510
    TORCH_ADAPTER torch_adapter.cpp
)
sgl_register_cce_kernel(
    ID cce_hyper_conn
    ARCH 3510
    VARIANT default
    SOURCE op_kernel/hyper_conn.cce
)
