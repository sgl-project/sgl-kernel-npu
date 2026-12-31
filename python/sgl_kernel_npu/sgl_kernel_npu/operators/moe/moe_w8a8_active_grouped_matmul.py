"""Public active-expert streaming W8A8 MoE grouped matmul + SwiGLU + down operator."""

import torch

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_OP_NAME = "moe.moe_w8a8_active_grouped_matmul"
_torch_native_fn = None


@register_impl(_OP_NAME, "auto", supported_generations={Generation.ARCH22})
@register_impl(_OP_NAME, "ascendc", supported_generations={Generation.ARCH22})
def _ascendc_impl(
    x: torch.Tensor,
    x_scale: torch.Tensor,
    w13_weight: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_weight: torch.Tensor,
    w2_scale: torch.Tensor,
    group_list: torch.Tensor,
    group_list_type: int = 1,
    full_row_min_tiles: int = 0,
    block_dim: int = 0,
) -> torch.Tensor:
    return torch.ops.npu.moe_w8a8_active_grouped_matmul(
        x,
        x_scale,
        w13_weight,
        w13_scale,
        w2_weight,
        w2_scale,
        group_list,
        group_list_type,
        full_row_min_tiles,
        block_dim,
    )


@register_impl(_OP_NAME, "torch_native", supported_generations={Generation.ARCH22})
def _torch_native_impl(
    x: torch.Tensor,
    x_scale: torch.Tensor,
    w13_weight: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_weight: torch.Tensor,
    w2_scale: torch.Tensor,
    group_list: torch.Tensor,
    group_list_type: int = 1,
    full_row_min_tiles: int = 0,
    block_dim: int = 0,
) -> torch.Tensor:
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.moe.moe_w8a8_active_grouped_matmul import (
            moe_w8a8_active_grouped_matmul as native_fn,
        )

        _torch_native_fn = native_fn
    return _torch_native_fn(
        x,
        x_scale,
        w13_weight,
        w13_scale,
        w2_weight,
        w2_scale,
        group_list,
        group_list_type,
        full_row_min_tiles,
        block_dim,
    )


@register_operator(_OP_NAME)
def moe_w8a8_active_grouped_matmul(
    x: torch.Tensor,
    x_scale: torch.Tensor,
    w13_weight: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_weight: torch.Tensor,
    w2_scale: torch.Tensor,
    group_list: torch.Tensor,
    group_list_type: int = 1,
    full_row_min_tiles: int = 0,
    block_dim: int = 0,
    *,
    impl: str = "auto",
) -> torch.Tensor:
    """Execute active-expert W8A8 MoE W13 grouped matmul, SwiGLU, dynamic quant, and streaming W2 down projection.

    Compacts `group_list` on device to skip empty experts and runs streaming `INT8 x INT8`
    grouped GEMMs only over active 16-row tiles without host synchronization. `auto` selects `ascendc`.

    Args:
        x (Tensor): Contiguous INT8 `[M, K]` permuted token activations (`K` multiple of 64 in `[64, 7168]`).
        x_scale (Tensor): Contiguous FP32 `[M]` or `[M, 1]` per-token input scales.
        w13_weight (Tensor): INT8 `[E, K, 2 * K2]` in `FRACTAL_NZ` format or 5-D packed `zN`
            `[E, (2 * K2) // 32, K // 16, 16, 32]`, with `K2` in `{128, 160, 256, 320, 512, 640, 768, 1024}`.
        w13_scale (Tensor): Contiguous FP32 `[E, 2 * K2]` per-channel gate/up weight scales.
        w2_weight (Tensor): INT8 `[E, K2, N2]` in `FRACTAL_NZ` format or 5-D packed `zN`
            `[E, N2 // 32, K2 // 16, 16, 32]`, with `N2` a multiple of 512 in `[512, 7168]`.
        w2_scale (Tensor): Contiguous FP32 `[E, N2]` per-channel down-projection weight scales.
        group_list (Tensor): Contiguous INT32 or INT64 `[E]` expert token counts or prefix sums (`1 <= E <= 1024`).
        group_list_type (int): `1` for per-expert token counts, `0` for cumulative prefix sums. Defaults to `1`.
        full_row_min_tiles (int): Tail-wave threshold below which W2 splits columns across Cube cores;
            `0` uses `(aic_cores * 2) // 3`.
        block_dim (int): Optional AI Cube core count override; `0` uses all available Cube cores.
        impl (str): Implementation selector (`"auto"`, `"ascendc"`, or `"torch_native"`).

    Returns:
        Tensor: BF16 `[M, N2]` expert down-projection output tensor (trailing unscheduled rows zero-filled).
    """
    return get_impl_by_name(_OP_NAME, impl)(
        x,
        x_scale,
        w13_weight,
        w13_scale,
        w2_weight,
        w2_scale,
        group_list,
        group_list_type,
        full_row_min_tiles,
        block_dim,
    )
