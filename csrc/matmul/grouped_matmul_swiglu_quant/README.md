# SGL GroupedMatmulSwigluQuant

This source is derived from `gmm/grouped_matmul_swiglu_quant` in
[CANN ops-transformer](https://gitcode.com/cann/ops-transformer/tree/d2f3da154d26a02e220dbd224f74dd1e5368b925/gmm/grouped_matmul_swiglu_quant)
at the commit pinned by the CANN 9.2.0 profile. The original notices are retained
in the source. The [upstream license](https://gitcode.com/cann/ops-transformer/blob/d2f3da154d26a02e220dbd224f74dd1e5368b925/LICENSE) applies to the imported source.

The repository builds this operator through its native CANN and Torch targets.
It supports optional SwiGLU clipping for W8A8 and W4A8 on Ascend A2/A3.
