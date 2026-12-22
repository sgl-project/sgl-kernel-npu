# Direct-launch CCE QSA indexer prep & logical-to-physical superkernels for Ascend 950 (3510) & 910C/910B (2201)
sgl_register_operator(
    ID cce_qsa_indexer
    EXECUTION_UNIT CCE
    SUPPORTED_ARCHS 2201 3510
    TORCH_ADAPTER torch_adapter.cpp
)
sgl_register_cce_kernel(
    ID cce_qsa_indexer
    ARCH 3510
    VARIANT default
    SOURCE op_kernel/qsa_indexer.cce
)
sgl_register_cce_kernel(
    ID cce_qsa_indexer
    ARCH 2201
    VARIANT default
    SOURCE op_kernel/qsa_indexer_arch22.cce
)
