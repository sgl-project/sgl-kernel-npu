# SGL GroupedMatmulSwigluQuant

This source is derived from `gmm/grouped_matmul_swiglu_quant` in
[CANN ops-transformer](https://gitcode.com/cann/ops-transformer/tree/d2f3da154d26a02e220dbd224f74dd1e5368b925/gmm/grouped_matmul_swiglu_quant)
at the commit pinned by the CANN 9.2.0 profile. The original notices and license
are included in this directory.

The SGL operator uses its own operator type and ACLNN symbols. It adds an
optional SwiGLU clipping limit for W8A8 and W4A8. The pinned ops-transformer
tree provides the CANN build system and the shared grouped-matmul dependencies.
