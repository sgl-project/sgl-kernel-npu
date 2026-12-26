"""Shared tile-budget constants for multi_router_topk.

Imported by both the public operator wrapper and the Triton implementation so
the accepted expert count and the kernel's on-chip tile budget stay in sync.
This module intentionally imports no torch, torch_npu or triton packages.
"""

# Live tiles are budgeted at two thirds of the vector-core unified buffer;
# the rest covers pipeline stages and alignment padding (same accounting as
# the indexer kernels).
UB_SPECIFICATION_KIB = 192
UB_TILE_BUDGET_KIB = UB_SPECIFICATION_KIB * 2 // 3
# During selection the unbiased and biased score tiles and their mask/reduction
# temporaries are live per row; output slots hold expert ids and gathered
# scores.
EXPERT_TILE_COPIES = 5
OUTPUT_TILE_COPIES = 2
# Largest power-of-two expert count whose worst-case single row
# (topk == experts, both expert and output tiles live) fits the UB budget.
MAX_EXPERTS_BY_UB_BUDGET = 1 << (
    (
        UB_TILE_BUDGET_KIB * 1024 // (4 * (EXPERT_TILE_COPIES + OUTPUT_TILE_COPIES))
    ).bit_length()
    - 1
)
